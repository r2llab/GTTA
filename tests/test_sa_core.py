import pytest

torch = pytest.importorskip("torch")

from gtta.sa import SAConfig, apply, context_loss, init_state, step
from gtta.sa.core import _loss_and_grad

SEQ, DIM, VOCAB = 23, 8, 31


def make(seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(SEQ, DIM, generator=g, dtype=dtype)
    weight = torch.randn(VOCAB, DIM, generator=g, dtype=dtype)
    bias = torch.randn(VOCAB, generator=g, dtype=dtype)
    ids = torch.randint(0, VOCAB, (SEQ,), generator=g)
    delta = 0.3 * torch.randn(DIM, generator=g, dtype=dtype)
    return hidden, weight, bias, ids, delta


def autograd_reference(hidden, weight, bias, ids, delta, mask=None):
    delta = delta.clone().requires_grad_(True)
    logits = (hidden[:-1] + delta) @ weight.T
    if bias is not None:
        logits = logits + bias
    losses = torch.nn.functional.cross_entropy(logits, ids[1:], reduction="none")
    if mask is None:
        loss = losses.mean()
    else:
        loss = (losses * mask[1:]).sum() / mask[1:].sum()
    loss.backward()
    return loss.detach(), delta.grad


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 5, 1024])
def test_closed_form_gradient_matches_autograd(use_bias, chunk_size):
    hidden, weight, bias, ids, delta = make()
    bias = bias if use_bias else None
    ref_loss, ref_grad = autograd_reference(hidden, weight, bias, ids, delta)
    loss, grad, n = _loss_and_grad(hidden, weight, bias, ids, delta, None, chunk_size)
    assert n.item() == SEQ - 1
    assert torch.allclose(loss.double(), ref_loss, atol=1e-5)
    assert torch.allclose(grad, ref_grad, atol=1e-10)


def test_masked_gradient_matches_autograd_and_ignores_masked_targets():
    hidden, weight, _, ids, delta = make(1)
    mask = torch.ones(SEQ, dtype=torch.float64)
    mask[5:12] = 0
    ref_loss, ref_grad = autograd_reference(hidden, weight, None, ids, delta, mask)
    loss, grad, n = _loss_and_grad(hidden, weight, None, ids, delta, mask, 4)
    assert n.item() == mask[1:].sum().item()
    assert torch.allclose(loss.double(), ref_loss, atol=1e-5)
    assert torch.allclose(grad, ref_grad, atol=1e-10)

    # Changing a masked target token must not change the gradient.
    ids2 = ids.clone()
    ids2[8] = (ids2[8] + 1) % VOCAB
    _, grad2, _ = _loss_and_grad(hidden, weight, None, ids2, delta, mask, 4)
    assert torch.allclose(grad, grad2, atol=1e-12)


def test_sgd_step_is_plain_gradient_descent():
    hidden, weight, _, ids, _ = make(2)
    cfg = SAConfig(lr=0.5, optimizer="sgd", weight_decay=0.0, extra_position_norm=False)
    state, losses = step(hidden, weight, ids, init_state(DIM, dtype=torch.float64), cfg)
    _, ref_grad = autograd_reference(hidden, weight, None, ids, torch.zeros(DIM, dtype=torch.float64))
    assert torch.allclose(state.delta, -0.5 * ref_grad, atol=1e-10)
    assert len(losses) == 1


def test_adam_matches_torch_optim_adam():
    hidden, weight, _, ids, _ = make(3)
    cfg = SAConfig(lr=0.05, steps=4, weight_decay=0.0, extra_position_norm=False)
    state, _ = step(hidden, weight, ids, init_state(DIM, dtype=torch.float64), cfg)

    delta = torch.zeros(DIM, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=cfg.lr, betas=cfg.betas, eps=cfg.eps)
    for _ in range(cfg.steps):
        opt.zero_grad()
        logits = (hidden[:-1] + delta) @ weight.T
        torch.nn.functional.cross_entropy(logits, ids[1:]).backward()
        opt.step()
    assert state.t == cfg.steps
    assert torch.allclose(state.delta, delta.detach(), atol=1e-8)


def test_default_config_reproduces_released_update():
    """One default step equals the hand-written update of the released vLLM patch."""
    hidden, weight, _, ids, _ = make(4)
    state, _ = step(hidden, weight, ids, init_state(DIM, dtype=torch.float64))

    # Reference: literal port of the released code (single step, no mask).
    lr, b1, b2, eps = 0.1, 0.9, 0.95, 1e-6
    probs = torch.softmax(hidden[:-1] @ weight.T, dim=-1)
    one_hot = torch.zeros_like(probs).scatter_(1, ids[1:].unsqueeze(1), 1.0)
    d_logits = (probs - one_hot) / (SEQ - 1)
    d_ptuning = (d_logits @ weight).mean(dim=0)
    m = (1 - b1) * d_ptuning
    v = (1 - b2) * d_ptuning**2
    update = lr * (m / (1 - b1)) / (torch.sqrt(v / (1 - b2)) + eps)
    assert torch.allclose(state.delta, -update, atol=1e-10)


def test_weight_decay_term():
    hidden, weight, _, ids, _ = make(5)
    start = init_state(DIM, dtype=torch.float64)
    start = type(start)(delta=torch.ones(DIM, dtype=torch.float64), m=start.m, v=start.v, t=0)
    base = SAConfig(optimizer="sgd", lr=0.1, weight_decay=0.0, extra_position_norm=False)
    decayed = SAConfig(optimizer="sgd", lr=0.1, weight_decay=0.5, extra_position_norm=False)
    a, _ = step(hidden, weight, ids, start, base)
    b, _ = step(hidden, weight, ids, start, decayed)
    assert torch.allclose(a.delta - b.delta, 0.1 * 0.5 * start.delta, atol=1e-12)


def test_step_lowers_context_loss_and_apply_adds_delta():
    hidden, weight, _, ids, _ = make(6)
    state0 = init_state(DIM, dtype=torch.float64)
    before = context_loss(hidden, weight, ids, state0)
    state, losses = step(hidden, weight, ids, state0, SAConfig(steps=5, lr=0.05))
    after = context_loss(hidden, weight, ids, state)
    assert after < before
    assert losses[0] == pytest.approx(before, abs=1e-5)
    assert torch.equal(apply(hidden, state), hidden + state.delta)
    assert apply(hidden, None) is hidden


def test_degenerate_inputs():
    hidden, weight, _, ids, _ = make(7)
    state0 = init_state(DIM, dtype=torch.float64)
    same, losses = step(hidden[:1], weight, ids[:1], state0)
    assert same is state0 and losses == []
    same, losses = step(hidden, weight, ids, state0, SAConfig(steps=0))
    assert same is state0 and losses == []
    with pytest.raises(ValueError):
        step(hidden, weight, ids[:-1], state0)
    with pytest.raises(ValueError):
        SAConfig(optimizer="rmsprop")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_precision_gradient_stays_accurate_on_long_repetitive_context(dtype):
    """Sums over thousands of positions must not be accumulated in half precision."""
    g = torch.Generator().manual_seed(8)
    seq, dim, vocab = 6000, 16, 64
    hidden = torch.randn(seq, dim, generator=g).to(dtype)
    weight = (0.5 * torch.randn(vocab, dim, generator=g)).to(dtype)
    ids = torch.randint(0, vocab, (seq,), generator=g)
    ids[::3] = 7  # one token repeated thousands of times
    delta = torch.zeros(dim, dtype=dtype)

    # Reference in float64 on the same (already rounded) inputs.
    _, ref, _ = _loss_and_grad(hidden.double(), weight.double(), None, ids, delta.double(), None, 1024)
    _, grad, _ = _loss_and_grad(hidden, weight, None, ids, delta, None, 1024)
    assert grad.dtype == dtype
    relative_error = (grad.double() - ref).norm() / ref.norm()
    assert relative_error < 0.02

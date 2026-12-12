import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from gtta import sa


@pytest.fixture()
def model():
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=50, n_positions=64, n_embd=16, n_layer=2, n_head=2)
    return transformers.GPT2LMHeadModel(cfg).eval()


@pytest.fixture()
def ids():
    return torch.randint(0, 50, (1, 20), generator=torch.Generator().manual_seed(1))


def logits_of(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def test_adapt_lowers_loss_and_hook_adds_w_delta(model, ids):
    base = logits_of(model, ids)
    adapter = sa.attach(model, lr=0.05, steps=3)
    assert torch.allclose(logits_of(model, ids), base)  # no state yet: unchanged

    before = adapter.loss(ids)
    losses = adapter.adapt(ids)
    assert len(losses) == 3 and losses[0] == pytest.approx(before, abs=1e-5)
    assert adapter.loss(ids) < before

    expected = base + adapter.head.weight @ adapter.state.delta
    assert torch.allclose(logits_of(model, ids), expected, atol=1e-5)


def test_reset_session_and_detach_restore_model(model, ids):
    base = logits_of(model, ids)
    adapter = sa.attach(model)
    with adapter.session():
        adapter.adapt(ids)
        assert not torch.allclose(logits_of(model, ids), base)
        adapter.reset()
        assert torch.allclose(logits_of(model, ids), base)
        adapter.adapt(ids)
    assert adapter.state is None
    assert torch.allclose(logits_of(model, ids), base)

    adapter.adapt(ids)
    adapter.detach()
    assert torch.allclose(logits_of(model, ids), base)
    assert len(adapter.head._forward_pre_hooks) == 0


def test_two_adapters_keep_separate_state(model, ids):
    other = transformers.GPT2LMHeadModel(model.config).eval()
    a, b = sa.attach(model), sa.attach(other)
    a.adapt(ids)
    assert b.state is None and a.state is not None


def test_generate_and_mask_options(model, ids):
    adapter = sa.attach(model, steps=1)
    out = adapter.generate(ids, max_new_tokens=3, do_sample=False, pad_token_id=0)
    assert out.shape == (1, 23)
    mask = torch.ones(20)
    mask[3:9] = 0
    adapter.adapt(ids, mask=mask)
    adapter.adapt(ids[0], mask=lambda t: torch.ones_like(t, dtype=torch.float))
    with pytest.raises(ValueError):
        adapter.adapt(ids, mask="user")  # needs a tokenizer
    with pytest.raises(ValueError):
        adapter.adapt(torch.cat([ids, ids]))

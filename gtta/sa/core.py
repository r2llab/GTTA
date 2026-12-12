"""Engine-agnostic math for Syntactic Alignment (SA).

SA learns one vector ``delta`` of size ``hidden_dim``. It is added to the final
hidden states ``H`` (the input of the LM head), so the adapted logits are

    logits' = (H + delta) @ W^T (+ b)

``delta`` is trained with a next-token cross-entropy loss on the agent's own
input context. Because ``delta`` enters after the transformer, the gradient has
a closed form and needs no backward pass through the model:

    grad = W^T @ sum_t (softmax(logits'_t) - onehot(y_t)) / num_targets

Everything here needs only ``torch`` and works with any model that exposes its
final hidden states and LM head weight.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch


@dataclass(frozen=True)
class SAConfig:
    """Hyper-parameters of the SA update.

    The defaults reproduce the released vLLM patch (Adam with weight decay).
    Use ``optimizer="sgd"`` for the plain gradient step of Eq. 3 in the paper.

    Attributes:
        lr: learning rate (``PA_LR`` in the legacy code).
        steps: update steps per call to :func:`step` (``PA_STEPS``).
        optimizer: ``"adam"`` or ``"sgd"``.
        betas, eps, weight_decay: Adam constants. ``weight_decay`` is applied
            as ``delta -= lr * weight_decay * delta`` (also for SGD).
        extra_position_norm: the released code divides the gradient by the
            number of target positions twice (once in the mean loss, once more
            when averaging over positions). ``True`` keeps that behaviour.
            ``False`` uses the exact gradient of the mean cross-entropy. With
            Adam this only matters through ``eps``; with SGD it rescales the
            step by the context length.
        chunk_size: positions processed at once. Memory is
            ``chunk_size x vocab_size`` instead of ``context_length x vocab_size``.
    """

    lr: float = 0.1
    steps: int = 1
    optimizer: str = "adam"
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-6
    weight_decay: float = 1e-5
    extra_position_norm: bool = True
    chunk_size: int = 1024

    def __post_init__(self) -> None:
        if self.optimizer not in ("adam", "sgd"):
            raise ValueError(f"optimizer must be 'adam' or 'sgd', got {self.optimizer!r}")
        if self.steps < 0:
            raise ValueError("steps must be >= 0")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")


@dataclass(frozen=True)
class SAState:
    """The adaptation vector and its optimizer state. Immutable; ``step`` returns a new one."""

    delta: torch.Tensor
    m: torch.Tensor
    v: torch.Tensor
    t: int = 0


def init_state(
    hidden_dim: int,
    device: Optional[torch.device | str] = None,
    dtype: Optional[torch.dtype] = None,
) -> SAState:
    """A fresh state: ``delta = 0``. Call this at every reset (new episode or turn)."""
    zeros = torch.zeros(hidden_dim, device=device, dtype=dtype)
    return SAState(delta=zeros, m=zeros.clone(), v=zeros.clone(), t=0)


def apply(hidden: torch.Tensor, state: Optional[SAState]) -> torch.Tensor:
    """Add the adaptation vector to final hidden states of any shape ``[..., hidden_dim]``."""
    if state is None:
        return hidden
    return hidden + state.delta.to(device=hidden.device, dtype=hidden.dtype)


def _check_inputs(hidden, lm_head_weight, input_ids, mask):
    if hidden.dim() != 2:
        raise ValueError(f"hidden must be [seq_len, hidden_dim], got {tuple(hidden.shape)}")
    if input_ids.dim() != 1 or input_ids.shape[0] != hidden.shape[0]:
        raise ValueError("input_ids must be [seq_len] and match hidden")
    if lm_head_weight.dim() != 2 or lm_head_weight.shape[1] != hidden.shape[1]:
        raise ValueError("lm_head_weight must be [vocab_size, hidden_dim]")
    if mask is not None and mask.shape != input_ids.shape:
        raise ValueError("mask must have the same shape as input_ids")


@torch.no_grad()
def _loss_and_grad(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    input_ids: torch.Tensor,
    delta: torch.Tensor,
    mask: Optional[torch.Tensor],
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean next-token loss and its exact gradient w.r.t. ``delta``.

    Returns ``(loss, grad, num_targets)``. Position ``t`` predicts token
    ``t + 1``; ``mask[t + 1] == 0`` removes that target.
    """
    targets = input_ids[1:]
    num_positions = targets.shape[0]

    # Sums are accumulated in float32 (or float64 if the inputs are): half precision
    # cannot hold counts or probability sums over thousands of positions.
    acc = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    target_mask = None if mask is None else mask[1:].to(device=hidden.device, dtype=acc)

    loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float64)
    # Sum over positions of (probs - onehot), kept in vocab space until the end.
    residual_sum = torch.zeros(weight.shape[0], device=hidden.device, dtype=acc)

    for start in range(0, num_positions, chunk_size):
        end = min(start + chunk_size, num_positions)
        logits = (hidden[start:end] + delta) @ weight.T
        if bias is not None:
            logits = logits + bias
        log_probs = torch.log_softmax(logits.to(acc), dim=-1)
        chunk_targets = targets[start:end]
        token_log_probs = log_probs.gather(1, chunk_targets.unsqueeze(1)).squeeze(1)
        probs = log_probs.exp()
        del logits, log_probs

        if target_mask is None:
            loss_sum -= token_log_probs.double().sum()
            residual_sum += probs.sum(dim=0)
            residual_sum.index_add_(0, chunk_targets, -torch.ones_like(chunk_targets, dtype=acc))
        else:
            chunk_mask = target_mask[start:end]
            loss_sum -= (token_log_probs.double() * chunk_mask.double()).sum()
            residual_sum += (probs * chunk_mask.unsqueeze(1)).sum(dim=0)
            residual_sum.index_add_(0, chunk_targets, -chunk_mask)
        del probs

    if target_mask is None:
        num_targets = torch.tensor(float(num_positions), device=hidden.device)
    else:
        num_targets = target_mask.sum().float()
    denom = num_targets.clamp_min(1.0).to(acc)
    loss = (loss_sum / denom.double()).float()
    # The mean residual is small and well scaled, so the final product can use the model dtype.
    grad = ((residual_sum / denom).to(weight.dtype) @ weight).to(hidden.dtype)
    return loss, grad, num_targets


@torch.no_grad()
def context_loss(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    input_ids: torch.Tensor,
    state: Optional[SAState] = None,
    mask: Optional[torch.Tensor] = None,
    lm_head_bias: Optional[torch.Tensor] = None,
    chunk_size: int = 1024,
) -> float:
    """Mean next-token loss of the context under the current ``delta`` (no update)."""
    _check_inputs(hidden, lm_head_weight, input_ids, mask)
    delta = (
        torch.zeros(hidden.shape[1], device=hidden.device, dtype=hidden.dtype)
        if state is None
        else state.delta.to(device=hidden.device, dtype=hidden.dtype)
    )
    loss, _, _ = _loss_and_grad(
        hidden, lm_head_weight, lm_head_bias, input_ids, delta, mask, chunk_size
    )
    return loss.item()


@torch.no_grad()
def step(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    input_ids: torch.Tensor,
    state: SAState,
    cfg: SAConfig = SAConfig(),
    mask: Optional[torch.Tensor] = None,
    lm_head_bias: Optional[torch.Tensor] = None,
) -> tuple[SAState, list[float]]:
    """Run ``cfg.steps`` SA updates on one context.

    Args:
        hidden: ``[seq_len, hidden_dim]`` final hidden states of the context,
            i.e. the input of the LM head, *without* ``delta`` applied.
        lm_head_weight: ``[vocab_size, hidden_dim]`` output projection.
        input_ids: ``[seq_len]`` token ids of the context.
        state: current state, from :func:`init_state` or a previous call.
        cfg: hyper-parameters.
        mask: optional ``[seq_len]`` tensor; tokens with ``0`` are not used as
            targets (see :mod:`gtta.sa.masking`).
        lm_head_bias: optional ``[vocab_size]`` bias of the LM head.

    Returns:
        The new state and the loss before each update step.
    """
    _check_inputs(hidden, lm_head_weight, input_ids, mask)
    if hidden.shape[0] < 2 or cfg.steps == 0:
        return state, []

    delta = state.delta.to(device=hidden.device, dtype=hidden.dtype)
    m = state.m.to(device=hidden.device, dtype=hidden.dtype)
    v = state.v.to(device=hidden.device, dtype=hidden.dtype)
    t = state.t
    beta1, beta2 = cfg.betas
    losses: list[float] = []

    for _ in range(cfg.steps):
        loss, grad, _ = _loss_and_grad(
            hidden, lm_head_weight, lm_head_bias, input_ids, delta, mask, cfg.chunk_size
        )
        losses.append(loss.item())
        if cfg.extra_position_norm:
            grad = grad / (hidden.shape[0] - 1)

        if cfg.optimizer == "adam":
            t += 1
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad * grad
            m_hat = m / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)
            update = cfg.lr * m_hat / (v_hat.sqrt() + cfg.eps)
        else:
            t += 1
            update = cfg.lr * grad
        delta = delta - update - cfg.lr * cfg.weight_decay * delta

    return replace(state, delta=delta, m=m, v=v, t=t), losses

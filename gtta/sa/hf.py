"""Syntactic Alignment for Hugging Face ``transformers`` causal language models.

Usage::

    from gtta import sa

    adapter = sa.attach(model, lr=0.1, steps=1)
    with adapter.session():                      # delta = 0 at the start of an episode
        for input_ids in episode_prompts:        # one prompt per agent step
            output = adapter.generate(input_ids, max_new_tokens=256)

All state lives on the adapter object, so several adapters (or sessions) never
share an adaptation vector.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Optional, Union

import torch

from .core import SAConfig, SAState, context_loss, init_state, step
from .masking import user_turn_mask

MaskArg = Union[None, str, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]


class SAAdapter:
    """Attaches SA to a model through a hook on the input of its LM head."""

    def __init__(self, model, tokenizer=None, config: Optional[SAConfig] = None, **overrides):
        head = model.get_output_embeddings()
        if head is None or not hasattr(head, "weight"):
            raise ValueError("model.get_output_embeddings() must return a module with a weight")
        self.model = model
        self.tokenizer = tokenizer
        self.config = SAConfig(**overrides) if config is None else config
        if config is not None and overrides:
            raise ValueError("pass either config or keyword overrides, not both")
        self.head = head
        self.state: Optional[SAState] = None
        self.losses: list[list[float]] = []
        self._capturing = False
        self._captured: Optional[torch.Tensor] = None
        self._handle = head.register_forward_pre_hook(self._pre_hook)

    # -- hook ---------------------------------------------------------------
    def _pre_hook(self, module, args):
        hidden = args[0]
        if self._capturing:
            self._captured = hidden.detach()
            return None
        if self.state is None:
            return None
        delta = self.state.delta.to(device=hidden.device, dtype=hidden.dtype)
        return (hidden + delta,) + tuple(args[1:])

    # -- state --------------------------------------------------------------
    def reset(self) -> None:
        """Set ``delta`` back to zero. Call at the start of an episode (or turn)."""
        weight = self.head.weight
        self.state = init_state(weight.shape[1], device=weight.device, dtype=weight.dtype)
        self.losses = []

    @contextmanager
    def session(self):
        """Reset on entry; remove the adaptation on exit."""
        self.reset()
        try:
            yield self
        finally:
            self.state = None

    def detach(self) -> None:
        """Remove the hook and the adaptation. The model is back to its original behaviour."""
        self._handle.remove()
        self.state = None

    # -- update -------------------------------------------------------------
    def _as_1d(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dim() == 2:
            if input_ids.shape[0] != 1:
                raise ValueError("SA adapts on one context at a time (batch size 1)")
            return input_ids[0]
        if input_ids.dim() != 1:
            raise ValueError("input_ids must be [seq_len] or [1, seq_len]")
        return input_ids

    def _hidden(self, ids: torch.Tensor, model_kwargs: dict) -> torch.Tensor:
        self._capturing, self._captured = True, None
        try:
            with torch.no_grad():
                self.model(input_ids=ids.unsqueeze(0), **model_kwargs)
        finally:
            self._capturing = False
        if self._captured is None:
            raise RuntimeError("the LM head was not called during the forward pass")
        hidden, self._captured = self._captured, None
        return hidden[0]

    def _resolve_mask(self, mask: MaskArg, ids: torch.Tensor) -> Optional[torch.Tensor]:
        if mask is None:
            return None
        if isinstance(mask, torch.Tensor):
            return self._as_1d(mask).to(ids.device)
        if callable(mask):
            return mask(ids)
        if mask == "user":
            if self.tokenizer is None:
                raise ValueError('mask="user" needs a tokenizer: sa.attach(model, tokenizer)')
            return user_turn_mask(ids, self.tokenizer)
        raise ValueError(f"unknown mask: {mask!r}")

    def adapt(self, input_ids: torch.Tensor, mask: MaskArg = None, **model_kwargs) -> list[float]:
        """Update ``delta`` on one context. Returns the loss before each step.

        Args:
            input_ids: ``[seq_len]`` or ``[1, seq_len]`` token ids of the prompt.
            mask: ``None`` (all tokens are targets), ``"user"`` (drop ChatML user
                turns), a ``[seq_len]`` tensor, or a function of the ids.
        """
        if self.state is None:
            self.reset()
        ids = self._as_1d(input_ids).to(self.head.weight.device)
        hidden = self._hidden(ids, model_kwargs)
        self.state, losses = step(
            hidden,
            self.head.weight.detach(),
            ids,
            self.state,
            self.config,
            mask=self._resolve_mask(mask, ids),
            lm_head_bias=getattr(self.head, "bias", None),
        )
        self.losses.append(losses)
        return losses

    def loss(self, input_ids: torch.Tensor, mask: MaskArg = None, **model_kwargs) -> float:
        """Context loss under the current ``delta``, without updating it."""
        ids = self._as_1d(input_ids).to(self.head.weight.device)
        hidden = self._hidden(ids, model_kwargs)
        return context_loss(
            hidden,
            self.head.weight.detach(),
            ids,
            self.state,
            mask=self._resolve_mask(mask, ids),
            lm_head_bias=getattr(self.head, "bias", None),
            chunk_size=self.config.chunk_size,
        )

    def generate(self, input_ids: torch.Tensor, mask: MaskArg = None, **generate_kwargs):
        """Adapt on the prompt, then call ``model.generate`` with ``delta`` applied."""
        self.adapt(input_ids, mask=mask)
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        return self.model.generate(input_ids.to(self.head.weight.device), **generate_kwargs)


def attach(model, tokenizer=None, config: Optional[SAConfig] = None, **overrides) -> SAAdapter:
    """Attach SA to ``model``. Keyword arguments override :class:`SAConfig` fields."""
    return SAAdapter(model, tokenizer, config, **overrides)

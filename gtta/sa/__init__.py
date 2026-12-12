"""Syntactic Alignment (SA).

``core`` holds the engine-agnostic math (needs only ``torch``).
``hf`` attaches SA to any Hugging Face causal language model.
"""

from .core import SAConfig, SAState, apply, context_loss, init_state, step
from .masking import find_spans, role_span_mask, user_turn_mask

__all__ = [
    "SAConfig",
    "SAState",
    "apply",
    "attach",
    "context_loss",
    "find_spans",
    "init_state",
    "role_span_mask",
    "step",
    "user_turn_mask",
    "SAAdapter",
]


def __getattr__(name):
    # Imported lazily so that the core works without ``transformers``.
    if name in ("attach", "SAAdapter"):
        from . import hf

        return getattr(hf, name)
    raise AttributeError(f"module 'gtta.sa' has no attribute {name!r}")

"""Step 4 of Dynamics Grounding: turn rules into prompt text."""

from __future__ import annotations

import json
from typing import Iterable, Optional

from .schema import Rule
from .store import RulesLike, group

PLAIN_HEADER = (
    "Here are environment dynamics observed in this environment. Each line gives a state, "
    "an action, and how the environment changed. Use them to predict the effect of your actions."
)


def select(rules: RulesLike, envs: Optional[Iterable[str]] = None) -> list[Rule]:
    """Rules of the given environments, in the order of ``envs``. ``None`` selects all."""
    grouped = group(rules)
    names = list(grouped) if envs is None else [e for e in envs if e in grouped]
    return [rule for name in names for rule in grouped[name]]


def render(rules: RulesLike, envs: Optional[Iterable[str]] = None, style: str = "plain") -> str:
    """Render rules as text to add to the agent's prompt.

    Args:
        rules: a list of rules or an ``{env: rules}`` mapping (from ``load``).
        envs: only these environments; unknown names are skipped.
        style: ``"plain"`` is a readable bullet list with a one-line header.
            ``"bfcl"`` and ``"webarena"`` give one JSON object per line in the
            format the benchmark prompts describe, without a header.

    Returns an empty string when no rule is selected.
    """
    chosen = select(rules, envs)
    if not chosen:
        return ""
    if style == "plain":
        lines = [
            f"- State: {r.initial_state} | Action: {r.action} | Effect: {r.effect}" for r in chosen
        ]
        return PLAIN_HEADER + "\n" + "\n".join(lines)
    return "\n".join(json.dumps(r.to_legacy_dict(style)) for r in chosen)

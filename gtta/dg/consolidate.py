"""Step 3 of Dynamics Grounding: filter trivial, repetitive and instance-specific rules."""

from __future__ import annotations

import json
from typing import Optional, Sequence, Union

from .llm import LLM, chat, load_prompt, parse_json
from .schema import Rule

_USER_MESSAGE = {
    "bfcl": "Environment: {env}\nDynamics: {rules}",
    "webarena": "Environment Dynamics: {rules}",
}


def consolidate(
    rules: Sequence[Rule],
    llm: Union[str, LLM],
    style: str = "webarena",
    prompt: Optional[str] = None,
    env: Optional[str] = None,
) -> list[Rule]:
    """Filter the rules of **one** environment with a (reasoning) LLM.

    Args:
        rules: rules of a single environment.
        llm: a model name or an ``llm`` callable. The paper uses ``o3``.
        style: ``"webarena"`` (web navigation) or ``"bfcl"`` (function calling).
            Selects the packaged prompt and the item format shown to the model.
        prompt: custom system prompt instead of the packaged one.
        env: environment name; defaults to the one on the rules.
    """
    if style not in _USER_MESSAGE:
        raise ValueError(f"style must be one of {sorted(_USER_MESSAGE)}, got {style!r}")
    rules = list(rules)
    if not rules:
        return []
    envs = {r.env for r in rules}
    if env is None:
        if len(envs) != 1:
            raise ValueError(f"consolidate one environment at a time, got {sorted(envs)}")
        env = rules[0].env

    payload = json.dumps([r.to_legacy_dict(style) for r in rules])
    reply = chat(
        llm,
        prompt or load_prompt(f"consolidate_{style}"),
        _USER_MESSAGE[style].format(env=env, rules=payload),
    )
    items = parse_json(reply)
    if not isinstance(items, list):
        raise ValueError(f"expected a JSON list of rules, got: {reply[:200]!r}")
    source = rules[0].source if len({r.source for r in rules}) == 1 else None
    return [Rule.from_dict(i, env=env, source=source) for i in items if isinstance(i, dict)]

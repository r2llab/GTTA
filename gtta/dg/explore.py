"""Step 1 of Dynamics Grounding: decide what to explore."""

from __future__ import annotations

import json
from typing import Any, Optional, Union

from .llm import LLM, chat, load_prompt, parse_json


def synthesize_goals(
    env: str, description: str, n: int, llm: Union[str, LLM], prompt: Optional[str] = None
) -> list[str]:
    """Ask an LLM for ``n`` exploration goals for an environment.

    Args:
        env: name of the environment, e.g. ``"gorilla_file_system"``.
        description: what the agent can do there, e.g. the function docs.
        n: number of goals.
        llm: a model name or an ``llm`` callable (see :mod:`gtta.dg.llm`).
        prompt: system prompt; ``${N}`` is replaced by ``n``.
    """
    system = (prompt or load_prompt("goal_synthesis")).replace("${N}", str(n))
    reply = chat(llm, system, f"Environment: {env}\nFunctions: {description}")
    goals = parse_json(reply)
    if not isinstance(goals, list) or not all(isinstance(g, str) for g in goals):
        raise ValueError(f"expected a JSON list of strings, got: {reply[:200]!r}")
    return goals


def synthesize_personas(
    site: str,
    examples: list[dict[str, Any]],
    n: int,
    llm: Union[str, LLM],
    prompt: Optional[str] = None,
) -> list[dict[str, str]]:
    """Ask an LLM for ``n`` user personas (``{"persona", "description"}``) for a website."""
    system = (prompt or load_prompt("persona_synthesis")).replace("${N}", str(n))
    reply = chat(llm, system, f"Website: {site}\nExample output: {json.dumps(examples, indent=2)}")
    personas = parse_json(reply)
    if isinstance(personas, dict) and "personas" in personas:
        personas = personas["personas"]
    if not isinstance(personas, list) or not all(isinstance(p, dict) for p in personas):
        raise ValueError(f"expected a JSON list of personas, got: {reply[:200]!r}")
    return personas

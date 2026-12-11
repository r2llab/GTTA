"""A minimal LLM interface.

Every DG function takes ``llm``: any callable that maps chat messages
(``[{"role": ..., "content": ...}, ...]``) to the reply text. Wrap your own
client in a function, or use :func:`openai_llm` for OpenAI-compatible endpoints
(OpenAI, vLLM, Together, ...).
"""

from __future__ import annotations

import json
import re
from importlib import resources
from typing import Any, Callable, Optional, Union

Messages = list[dict[str, str]]
LLM = Callable[[Messages], str]


def openai_llm(
    model: str, base_url: Optional[str] = None, api_key: Optional[str] = None, **params: Any
) -> LLM:
    """An ``llm`` backed by an OpenAI-compatible chat endpoint.

    The API key is read from ``OPENAI_API_KEY`` unless given. Extra keyword
    arguments (``temperature``, ``top_p``, ...) are sent with every request.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise ImportError('openai_llm needs the openai package: pip install "gtta[openai]"') from exc

    client = OpenAI(base_url=base_url, api_key=api_key)

    def call(messages: Messages) -> str:
        response = client.chat.completions.create(model=model, messages=messages, **params)
        return response.choices[0].message.content or ""

    return call


def as_llm(llm: Union[str, LLM]) -> LLM:
    """Accept a model name (OpenAI-compatible) or a callable."""
    return openai_llm(llm) if isinstance(llm, str) else llm


def chat(llm: Union[str, LLM], system: str, user: str) -> str:
    return as_llm(llm)([{"role": "system", "content": system}, {"role": "user", "content": user}])


def load_prompt(name: str) -> str:
    """Read a packaged prompt, e.g. ``load_prompt("goal_synthesis")``."""
    return resources.files("gtta.dg").joinpath("prompts", f"{name}.txt").read_text(encoding="utf-8")


def parse_json(text: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences and surrounding text."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    candidates = [cleaned]
    if fenced:
        candidates.append(fenced.group(1).strip())
    for pattern in (r"\[.*\]", r"\{.*\}"):
        match = re.search(pattern, cleaned, re.DOTALL)
        if match:
            candidates.append(match.group(0))
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"could not parse JSON from model output: {text[:200]!r}")

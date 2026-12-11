"""Dynamics Grounding (DG).

Pipeline: decide what to explore (``synthesize_goals`` / ``synthesize_personas``),
turn interaction into rules (``Recorder`` / ``extract``), filter them
(``consolidate``), store them (``save`` / ``load``), and add them to the prompt
(``render``). Only ``load`` and ``render`` are needed at test time.
"""

from .consolidate import consolidate
from .explore import synthesize_goals, synthesize_personas
from .extract import Recorder, extract, format_trajectory
from .llm import LLM, load_prompt, openai_llm, parse_json
from .render import render, select
from .schema import Rule
from .store import group, load, save

__all__ = [
    "LLM",
    "Recorder",
    "Rule",
    "consolidate",
    "extract",
    "format_trajectory",
    "group",
    "load",
    "load_prompt",
    "openai_llm",
    "parse_json",
    "render",
    "save",
    "select",
    "synthesize_goals",
    "synthesize_personas",
]

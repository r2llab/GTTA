"""The one data type of Dynamics Grounding: an environment rule."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

# Legacy field names used by the two benchmark pipelines.
_ACTION_KEYS = ("action", "action_taken")
_EFFECT_KEYS = ("effect", "environmental_dynamics")
_LEGACY_ACTION_KEY = {"bfcl": "action_taken", "webarena": "action"}


@dataclass(frozen=True)
class Rule:
    """What happens when ``action`` is taken in ``initial_state``.

    Attributes:
        env: environment the rule belongs to (a website, an API class, ...).
        initial_state: relevant state before the action.
        action: the action taken.
        effect: how the environment changed.
        source: optional provenance, e.g. the model that explored.
    """

    env: str
    initial_state: str
    action: str
    effect: str
    source: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], env: Optional[str] = None, source: Optional[str] = None) -> "Rule":
        """Build a rule from the new format or from either legacy format."""
        if not isinstance(data, dict):
            raise TypeError(f"a rule must be a dict, got {type(data).__name__}")
        action = next((data[k] for k in _ACTION_KEYS if k in data), None)
        effect = next((data[k] for k in _EFFECT_KEYS if k in data), None)
        rule_env = data.get("env", env)
        missing = [
            name
            for name, value in (("env", rule_env), ("action", action), ("effect", effect))
            if value is None
        ]
        if missing:
            raise ValueError(f"rule is missing {missing}: {data}")
        return cls(
            env=str(rule_env),
            initial_state=_text(data.get("initial_state", "")),
            action=_text(action),
            effect=_text(effect),
            source=data.get("source", source),
        )

    def to_dict(self) -> dict[str, Any]:
        """The canonical format (used in ``.jsonl`` files)."""
        data = asdict(self)
        if data["source"] is None:
            del data["source"]
        return data

    def to_legacy_dict(self, style: str) -> dict[str, str]:
        """The three-field item the benchmark prompts expect.

        ``style="bfcl"`` uses ``action_taken``; ``style="webarena"`` uses ``action``.
        """
        if style not in _LEGACY_ACTION_KEY:
            raise ValueError(f"style must be one of {sorted(_LEGACY_ACTION_KEY)}, got {style!r}")
        return {
            "initial_state": self.initial_state,
            _LEGACY_ACTION_KEY[style]: self.action,
            "environmental_dynamics": self.effect,
        }


def _text(value: Any) -> str:
    return value if isinstance(value, str) else str(value)

"""Save and load rules.

Two file formats:

- ``.jsonl``: one canonical rule per line (``env``, ``initial_state``,
  ``action``, ``effect``). Recommended.
- ``.json``: ``{env: [item, ...]}`` with the legacy three-field items. This is
  what the benchmark code and the shipped WebArena files use.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Optional, Union

from .schema import Rule

Dynamics = dict[str, list[Rule]]
RulesLike = Union[Iterable[Rule], Mapping[str, Iterable[Rule]]]


def group(rules: RulesLike) -> Dynamics:
    """Normalise a list of rules or an ``{env: rules}`` mapping to ``{env: [Rule]}``."""
    if isinstance(rules, Mapping):
        return {env: list(items) for env, items in rules.items()}
    grouped: Dynamics = {}
    for rule in rules:
        grouped.setdefault(rule.env, []).append(rule)
    return grouped


def save(rules: RulesLike, path: Union[str, Path], style: str = "webarena") -> None:
    """Write rules to ``path``. ``style`` picks the legacy item format for ``.json`` files."""
    path = Path(path)
    grouped = group(rules)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        with path.open("w", encoding="utf-8") as f:
            for items in grouped.values():
                for rule in items:
                    f.write(json.dumps(rule.to_dict()) + "\n")
    else:
        data = {env: [r.to_legacy_dict(style) for r in items] for env, items in grouped.items()}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load(path: Union[str, Path], env: Optional[str] = None, source: Optional[str] = None) -> Dynamics:
    """Read rules from a ``.jsonl`` or ``.json`` file into ``{env: [Rule]}``.

    ``env`` is needed only for a ``.json`` file that holds a bare list of items.
    Entries that are not rule objects (for example a model reply that failed to
    parse and was stored as a string) raise ``ValueError``.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
        return group(Rule.from_dict(i, env=env, source=source) for i in items)

    data = json.loads(text)
    if isinstance(data, list):
        if env is None:
            raise ValueError(f"{path} holds a bare list; pass env=...")
        data = {env: data}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object or a list")
    dynamics: Dynamics = {}
    for name, items in data.items():
        if not isinstance(items, list):
            raise ValueError(f"{path}: rules of {name!r} are not a list (unparsed model output?)")
        dynamics[name] = [Rule.from_dict(i, env=name, source=source) for i in items]
    return dynamics

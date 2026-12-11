"""Step 2 of Dynamics Grounding: turn interaction into rules.

Two ways, matching the two benchmark pipelines:

- :class:`Recorder`: call ``observe(before, action, after)`` after every step
  of your own agent loop (WebArena style).
- :func:`extract`: give a finished trajectory (BFCL style).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

from .llm import LLM, chat, load_prompt, parse_json
from .schema import Rule


class Recorder:
    """Collects rules while your agent explores.

    Example::

        rec = Recorder(env="shopping", llm="gpt-4.1")
        obs = environment.reset()
        while not done:
            action = agent.act(obs, known=rec.summary())
            next_obs = environment.step(action)
            rec.observe(obs, action, next_obs)
            obs = next_obs
        rules = rec.rules
    """

    def __init__(
        self,
        env: str,
        llm: Optional[Union[str, LLM]] = None,
        prompt: Optional[str] = None,
        source: Optional[str] = None,
    ):
        self.env = env
        self.llm = llm
        self.prompt = prompt
        self.source = source
        self.rules: list[Rule] = []

    def observe(self, before: Any, action: Any, after: Any) -> Rule:
        """Summarise one transition with the LLM and store it."""
        if self.llm is None:
            raise ValueError("Recorder.observe needs an llm; use Recorder.add for ready-made rules")
        user = f"Initial state:\n{before}\nFinal state:\n{after}\nAction: {action}"
        reply = chat(self.llm, self.prompt or load_prompt("extract_step"), user)
        data = parse_json(reply)
        if not isinstance(data, dict) or "environmental_dynamics" not in data:
            raise ValueError(f"expected initial_state and environmental_dynamics, got: {reply[:200]!r}")
        return self.add(data.get("initial_state", ""), action, data["environmental_dynamics"])

    def add(self, initial_state: Any, action: Any, effect: Any) -> Rule:
        """Store a rule you already have (no LLM call)."""
        rule = Rule(self.env, str(initial_state), str(action), str(effect), self.source)
        self.rules.append(rule)
        return rule

    def summary(self) -> str:
        """The (state, action) pairs tried so far, to steer the agent to new actions."""
        return "\n".join(
            str({"initial_state": r.initial_state, "action": r.action}) for r in self.rules
        )


def format_trajectory(env: str, goal: str, steps: Sequence[tuple[Any, Any]]) -> str:
    """Render ``(action, observation)`` steps as the text the extraction prompt expects."""
    lines = [f"Environment:\n{env}\nGoal:\n{goal}\nInteraction Log:"]
    for index, (action, observation) in enumerate(steps, start=1):
        lines.append(f"Step {index}:\nAssistant: {action}\nEnvironment: {observation}")
    return "\n".join(lines) + "\n"


def extract(
    env: str,
    goal: str,
    steps: Sequence[tuple[Any, Any]],
    llm: Union[str, LLM],
    prompt: Optional[str] = None,
    source: Optional[str] = None,
) -> list[Rule]:
    """Extract rules from one finished exploration trajectory.

    Args:
        env: environment name stored on the rules.
        goal: the exploration goal of this trajectory.
        steps: ``(action, observation)`` pairs in order.
        llm: a model name or an ``llm`` callable.
    """
    reply = chat(llm, prompt or load_prompt("extract_trajectory"), format_trajectory(env, goal, steps))
    items = parse_json(reply)
    if isinstance(items, dict):
        items = [items]
    return [Rule.from_dict(i, env=env, source=source) for i in items if isinstance(i, dict)]

"""Dynamics Grounding end to end on a toy environment.

Runs offline with a scripted "LLM". Replace ``scripted_llm`` with
``dg.openai_llm("gpt-4.1")`` (or any function ``messages -> str``) for real use.

    python examples/dg_quickstart.py
"""

import json

from gtta import dg


class Door:
    """A toy environment with one non-obvious rule: the door needs the key."""

    def __init__(self):
        self.has_key, self.open = False, False

    def state(self):
        return {"has_key": self.has_key, "door_open": self.open}

    def step(self, action):
        if action == "take_key":
            self.has_key = True
        elif action == "open_door" and self.has_key:
            self.open = True
        return self.state()


def scripted_llm(messages):
    """Stands in for a real model so the example runs offline."""
    system, user = messages[0]["content"], messages[1]["content"]
    if "create 2 distinct goals" in system:
        return json.dumps(["Try to open the door right away.", "Take the key, then open the door."])
    if "Dynamics:" in user:  # consolidation: keep everything except "no change" duplicates
        items = json.loads(user.split("Dynamics: ", 1)[1])
        seen, kept = set(), []
        for item in items:
            key = (item["action_taken"], item["environmental_dynamics"])
            if key not in seen:
                seen.add(key)
                kept.append(item)
        return json.dumps(kept)
    before, rest = user.split("\nFinal state:\n")
    after = rest.split("\nAction: ")[0]
    before = before.replace("Initial state:\n", "")
    effect = "no change" if before == after else f"The state became {after}."
    return json.dumps({"initial_state": before, "environmental_dynamics": effect})


def main():
    llm = scripted_llm

    # 1. Decide what to explore.
    goals = dg.synthesize_goals("door", "take_key(), open_door()", n=2, llm=llm)

    # 2. Explore with your own agent loop; the recorder turns each step into a rule.
    recorder = dg.Recorder(env="door", llm=llm)
    plans = {goals[0]: ["open_door"], goals[1]: ["take_key", "open_door"]}
    for goal in goals:
        environment = Door()
        observation = environment.state()
        for action in plans[goal]:
            next_observation = environment.step(action)
            recorder.observe(observation, action, next_observation)
            observation = next_observation

    # 3. Filter and save.
    rules = dg.consolidate(recorder.rules, llm, style="bfcl")
    dg.save(rules, "door_dynamics.jsonl")

    # 4. At test time: load and add to the prompt.
    system_prompt = "You control a door.\n\n" + dg.render(dg.load("door_dynamics.jsonl"), envs=["door"])
    print(system_prompt)


if __name__ == "__main__":
    main()

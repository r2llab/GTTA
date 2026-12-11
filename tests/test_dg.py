import glob
import json
from pathlib import Path

import pytest

from gtta import dg
from gtta.dg.__main__ import main as cli

REPO = Path(__file__).resolve().parent.parent
SHIPPED = sorted(glob.glob(str(REPO / "WebArena" / "env_dynamics" / "*" / "all_env_dynamics*.json")))

BFCL_ITEM = {
    "initial_state": "No user is currently logged in.",
    "action_taken": 'search_messages(keyword="test")',
    "environmental_dynamics": "An error says that no user is logged in.",
}
WEB_ITEM = {
    "initial_state": "List of forums page",
    "action": "click [655] where [655] is Next",
    "environmental_dynamics": "The forums list advanced to page 2.",
}


class FakeLLM:
    """Returns canned replies and records the messages it was sent."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


# -- schema -------------------------------------------------------------------
def test_rule_reads_both_legacy_formats_and_round_trips():
    bfcl = dg.Rule.from_dict(BFCL_ITEM, env="MessageAPI")
    web = dg.Rule.from_dict(WEB_ITEM, env="reddit")
    assert bfcl.action == BFCL_ITEM["action_taken"] and bfcl.effect == BFCL_ITEM["environmental_dynamics"]
    assert bfcl.to_legacy_dict("bfcl") == BFCL_ITEM
    assert web.to_legacy_dict("webarena") == WEB_ITEM
    assert dg.Rule.from_dict(web.to_dict()) == web


def test_rule_rejects_incomplete_items():
    with pytest.raises(ValueError):
        dg.Rule.from_dict({"initial_state": "x", "action": "y"}, env="e")
    with pytest.raises(ValueError):
        dg.Rule.from_dict(WEB_ITEM)  # no env
    with pytest.raises(TypeError):
        dg.Rule.from_dict("not a dict", env="e")
    with pytest.raises(ValueError):
        dg.Rule.from_dict(WEB_ITEM, env="e").to_legacy_dict("unknown")


# -- store --------------------------------------------------------------------
@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: "/".join(Path(p).parts[-2:]))
def test_shipped_webarena_dynamics_load(path):
    dynamics = dg.load(path)
    assert set(dynamics) == {"shopping", "shopping_admin", "reddit", "gitlab", "map"}
    assert all(len(rules) > 0 for rules in dynamics.values())
    raw = json.loads(Path(path).read_text())
    assert {k: len(v) for k, v in raw.items()} == {k: len(v) for k, v in dynamics.items()}


def test_shipped_dynamics_exist():
    assert len(SHIPPED) == 6


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_save_load_round_trip(tmp_path, suffix):
    rules = [dg.Rule.from_dict(WEB_ITEM, env="reddit"), dg.Rule.from_dict(WEB_ITEM, env="map")]
    path = tmp_path / "sub" / f"rules{suffix}"
    dg.save(rules, path)
    assert dg.load(path) == {"reddit": [rules[0]], "map": [rules[1]]}


def test_load_bare_list_and_bad_content(tmp_path):
    bare = tmp_path / "task.json"
    bare.write_text(json.dumps([WEB_ITEM]))
    assert len(dg.load(bare, env="gitlab")["gitlab"]) == 1
    with pytest.raises(ValueError):
        dg.load(bare)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"reddit": "the model reply did not parse"}))
    with pytest.raises(ValueError):
        dg.load(bad)


# -- render -------------------------------------------------------------------
def test_render_bfcl_matches_the_old_join():
    raw = {"MessageAPI": [BFCL_ITEM, BFCL_ITEM], "TwitterAPI": [BFCL_ITEM]}
    dynamics = {env: [dg.Rule.from_dict(i, env=env) for i in items] for env, items in raw.items()}
    old = "\n".join(json.dumps(item) for item in raw["MessageAPI"])  # base_handler.py before the refactor
    assert dg.render(dynamics, envs=["MessageAPI"], style="bfcl") == old


def test_render_selection_and_styles():
    dynamics = {"reddit": [dg.Rule.from_dict(WEB_ITEM, env="reddit")], "map": []}
    assert dg.render(dynamics, envs=["nowhere"]) == ""
    assert dg.render(dynamics, envs=["map"]) == ""
    web = dg.render(dynamics, style="webarena")
    assert json.loads(web) == WEB_ITEM
    plain = dg.render(dynamics)
    assert plain.startswith(dg.render.__globals__["PLAIN_HEADER"]) and WEB_ITEM["action"] in plain
    assert len(dg.select(dynamics, ["reddit", "reddit_missing"])) == 1


# -- llm helpers --------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    ['[{"a": 1}]', '```json\n[{"a": 1}]\n```', 'Here you go:\n[{"a": 1}]\nDone.', '```\n[{"a": 1}]\n```'],
)
def test_parse_json_tolerates_fences_and_text(text):
    assert dg.parse_json(text) == [{"a": 1}]


def test_parse_json_raises_on_garbage():
    with pytest.raises(ValueError):
        dg.parse_json("no json here")


@pytest.mark.parametrize(
    "name",
    ["goal_synthesis", "persona_synthesis", "extract_step", "extract_trajectory", "consolidate_bfcl", "consolidate_webarena"],
)
def test_packaged_prompts_load(name):
    assert len(dg.load_prompt(name)) > 100


# -- pipeline with a fake LLM ---------------------------------------------------
def test_synthesize_goals_and_personas():
    llm = FakeLLM('["goal one", "goal two"]', '{"personas": [{"persona": "A", "description": "B"}]}')
    assert dg.synthesize_goals("fs", "ls(), cd()", 2, llm) == ["goal one", "goal two"]
    system = llm.calls[0][0]["content"]
    assert "create 2 distinct goals" in system and "${N}" not in system
    assert "Environment: fs\nFunctions: ls(), cd()" == llm.calls[0][1]["content"]
    assert dg.synthesize_personas("reddit", [], 1, llm) == [{"persona": "A", "description": "B"}]
    with pytest.raises(ValueError):
        dg.synthesize_goals("fs", "docs", 2, FakeLLM('{"not": "a list"}'))


def test_recorder_observe_add_and_summary():
    llm = FakeLLM('{"initial_state": "home", "environmental_dynamics": "a menu opened"}', "garbage")
    rec = dg.Recorder(env="shopping", llm=llm, source="fake")
    rule = rec.observe("tree before", "click [3]", "tree after")
    assert rule == dg.Rule("shopping", "home", "click [3]", "a menu opened", "fake")
    assert llm.calls[0][1]["content"] == "Initial state:\ntree before\nFinal state:\ntree after\nAction: click [3]"
    rec.add("cart", "click [9]", "no change")
    assert len(rec.rules) == 2
    assert rec.summary().splitlines()[0] == str({"initial_state": "home", "action": "click [3]"})
    with pytest.raises(ValueError):
        rec.observe("a", "b", "c")  # unparsable reply
    with pytest.raises(ValueError):
        dg.Recorder(env="x").observe("a", "b", "c")  # no llm


def test_extract_from_trajectory():
    llm = FakeLLM("```json\n" + json.dumps([BFCL_ITEM, "junk", BFCL_ITEM]) + "\n```")
    steps = [("[ls()]", '{"current_directory_content": []}'), ('[mkdir(dir_name="d")]', "None")]
    rules = dg.extract("gorilla_file_system", "explore mkdir", steps, llm)
    assert len(rules) == 2 and rules[0].env == "gorilla_file_system"
    assert llm.calls[0][1]["content"] == (
        "Environment:\ngorilla_file_system\nGoal:\nexplore mkdir\nInteraction Log:\n"
        'Step 1:\nAssistant: [ls()]\nEnvironment: {"current_directory_content": []}\n'
        'Step 2:\nAssistant: [mkdir(dir_name="d")]\nEnvironment: None\n'
    )


def test_consolidate_both_styles():
    web = [dg.Rule.from_dict(WEB_ITEM, env="reddit", source="m")] * 3
    llm = FakeLLM(json.dumps([WEB_ITEM]))
    kept = dg.consolidate(web, llm)
    assert kept == [web[0]]
    assert llm.calls[0][1]["content"] == "Environment Dynamics: " + json.dumps([WEB_ITEM] * 3)

    bfcl = [dg.Rule.from_dict(BFCL_ITEM, env="MessageAPI")]
    llm = FakeLLM("```json\n" + json.dumps([BFCL_ITEM]) + "\n```")
    assert dg.consolidate(bfcl, llm, style="bfcl") == bfcl
    assert llm.calls[0][1]["content"].startswith("Environment: MessageAPI\nDynamics: [")

    assert dg.consolidate([], FakeLLM()) == []
    with pytest.raises(ValueError):
        dg.consolidate(web + bfcl, FakeLLM())  # two environments
    with pytest.raises(ValueError):
        dg.consolidate(web, FakeLLM("I removed everything."))


# -- CLI ----------------------------------------------------------------------
def test_cli_convert_and_render(tmp_path, capsys):
    src = tmp_path / "in.json"
    src.write_text(json.dumps({"reddit": [WEB_ITEM]}))
    out = tmp_path / "out.jsonl"
    cli(["convert", str(src), "--out", str(out)])
    assert json.loads(out.read_text().strip())["env"] == "reddit"
    capsys.readouterr()
    cli(["render", str(out), "--env", "reddit", "--style", "webarena"])
    assert json.loads(capsys.readouterr().out) == WEB_ITEM


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: "/".join(Path(p).parts[-2:]))
def test_shipped_items_survive_the_rule_round_trip_unchanged(path):
    """The text rendered into prompts is identical to dumping the stored items."""
    for env, items in json.loads(Path(path).read_text()).items():
        for item in items:
            assert json.dumps(dg.Rule.from_dict(item, env=env).to_legacy_dict("webarena")) == json.dumps(item)

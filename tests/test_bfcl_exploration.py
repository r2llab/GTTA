"""BFCL exploration loop helpers (needs the bfcl package installed)."""

import pytest

base_handler = pytest.importorskip("bfcl.model_handler.base_handler")
utils = pytest.importorskip("bfcl.model_handler.utils")
normalize = base_handler.normalize_exploration_response


@pytest.mark.parametrize(
    "text, expected, stop",
    [
        ("[ls()]", "[ls()]", False),
        ('[touch(file_name="a.txt")]\n[ls()]', '[touch(file_name="a.txt"), ls()]', False),
        ('[pwd()]\n\n[ls(a=True)]\n###STOP', "[pwd(), ls(a=True)]", True),
        ('[create(title="x")]\n###STOP', '[create(title="x")]', True),
        ("###STOP", "", True),
        ("I will list files.\n[ls()]", "I will list files.\n[ls()]", False),
    ],
)
def test_normalize_exploration_response(text, expected, stop):
    assert normalize(text) == (expected, stop)


def test_normalized_multi_line_reply_decodes():
    merged, _ = normalize('[touch(file_name="a.txt")]\n[ls()]\n###STOP')
    assert utils.default_decode_execute_prompting(merged) == ["touch(file_name='a.txt')", "ls()"]


def test_non_string_reply_passes_through():
    assert normalize(None) == (None, False)


def test_env_dynamics_prompt_matches_released_code():
    import json

    from gtta import dg

    items = {
        "GorillaFileSystem": [
            {"initial_state": "a", "action_taken": "ls()", "environmental_dynamics": "x"},
            {"initial_state": "b", "action_taken": "pwd()", "environmental_dynamics": "y"},
        ],
        "TwitterAPI": [{"initial_state": "c", "action_taken": "post()", "environmental_dynamics": "z"}],
    }
    environments = ["GorillaFileSystem", "MathAPI", "TwitterAPI"]
    released = ""
    for env in environments:  # the loop of the released base_handler.py
        if env in items:
            released += "\n".join(json.dumps(item) for item in items[env])
    dynamics = {env: [dg.Rule.from_dict(i, env=env) for i in rules] for env, rules in items.items()}
    assert base_handler.render_env_dynamics(dynamics, environments) == released

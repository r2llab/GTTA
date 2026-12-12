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

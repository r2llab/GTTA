import pytest

torch = pytest.importorskip("torch")

from gtta.sa import find_spans, role_span_mask, user_turn_mask


def test_find_spans_inclusive_and_unterminated():
    ids = torch.tensor([9, 1, 2, 5, 5, 3, 7, 1, 2, 6, 3, 1, 2, 8])
    assert find_spans(ids, [1, 2], [3]) == [(1, 5), (7, 10)]


def test_role_span_mask():
    ids = torch.tensor([9, 1, 2, 5, 3, 7])
    assert role_span_mask(ids, [1, 2], [3]).tolist() == [1, 0, 0, 0, 0, 1]


def test_user_turn_mask_uses_tokenizer_markers():
    class Tok:
        table = {"<u>": [1, 2], "</u>": [3]}

        def encode(self, text, add_special_tokens=False):
            return self.table[text]

    ids = torch.tensor([4, 1, 2, 8, 3, 4])
    mask = user_turn_mask(ids, Tok(), user_start="<u>", user_end="</u>")
    assert mask.tolist() == [1, 0, 0, 0, 0, 1]

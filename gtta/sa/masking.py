"""Optional loss masks for Syntactic Alignment.

By default SA uses every context token as a target. These helpers build a mask
that removes some chat turns (for example user turns) from the loss.
"""

from __future__ import annotations

from typing import Sequence

import torch


def find_spans(
    input_ids: torch.Tensor, start_ids: Sequence[int], end_ids: Sequence[int]
) -> list[tuple[int, int]]:
    """Find ``(start, end)`` index pairs, both inclusive.

    A span begins at each occurrence of ``start_ids`` and ends at the last token
    of the next occurrence of ``end_ids`` after it. Starts with no following end
    are dropped.
    """
    ids = input_ids.tolist()
    start_ids, end_ids = list(start_ids), list(end_ids)
    n, ls, le = len(ids), len(start_ids), len(end_ids)
    if ls == 0 or le == 0:
        raise ValueError("start_ids and end_ids must be non-empty")

    spans = []
    for i in range(n - ls + 1):
        if ids[i : i + ls] != start_ids:
            continue
        for j in range(i + ls, n - le + 1):
            if ids[j : j + le] == end_ids:
                spans.append((i, j + le - 1))
                break
    return spans


def role_span_mask(
    input_ids: torch.Tensor, start_ids: Sequence[int], end_ids: Sequence[int]
) -> torch.Tensor:
    """A ``[seq_len]`` float mask that is ``0`` inside every span and ``1`` elsewhere."""
    mask = torch.ones(input_ids.shape[0], dtype=torch.float, device=input_ids.device)
    for start, end in find_spans(input_ids, start_ids, end_ids):
        mask[start : end + 1] = 0.0
    return mask


def user_turn_mask(
    input_ids: torch.Tensor,
    tokenizer,
    user_start: str = "<|im_start|>user",
    user_end: str = "<|im_end|>",
) -> torch.Tensor:
    """Mask out user turns. The default markers are ChatML (Qwen, etc.).

    For another chat format, pass the text that opens and closes a user turn,
    for example ``user_start="<|start_header_id|>user<|end_header_id|>"`` and
    ``user_end="<|eot_id|>"`` for Llama 3.
    """
    start_ids = tokenizer.encode(user_start, add_special_tokens=False)
    end_ids = tokenizer.encode(user_end, add_special_tokens=False)
    return role_span_mask(input_ids, start_ids, end_ids)

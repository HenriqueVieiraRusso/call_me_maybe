"""Constrained decoding helpers."""

from typing import Iterable, List

import numpy as np


def select_next_token(logits: List[float], valid_ids: Iterable[int]) -> int:
    """Return the id with the highest logit among the valid ids."""
    ids = list(valid_ids)
    if not ids:
        raise ValueError("valid_ids is empty")
    masked = np.full(len(logits), -np.inf)
    masked[ids] = np.array(logits)[ids]
    return int(masked.argmax())

"""Constrained decoding: pick the best token the rules allow."""

import json
from typing import Callable, Dict, List

import numpy as np
from llm_sdk import Small_LLM_Model

INVALID, PARTIAL, COMPLETE = "invalid", "partial", "complete"
MAX_TOKENS = 100


def encode(model: Small_LLM_Model, text: str) -> List[int]:
    """Turn text into a list of token ids.

    Args:
        model: The LLM.
        text: The text to encode.

    Returns:
        The token ids.
    """
    ids: List[int] = model.encode(text)[0].tolist()
    return ids


def build_table(model: Small_LLM_Model) -> Dict[int, str]:
    """Map every token id to the text it stands for (done once).

    Args:
        model: The LLM.

    Returns:
        A dict token id -> text, without tokens that have no usable text.
    """
    with open(model.get_path_to_vocab_file(), encoding="utf-8") as f:
        ids = json.load(f).values()
    table = {i: model.decode([i]) for i in ids}
    return {i: s for i, s in table.items() if s and "�" not in s}


def generate(model: Small_LLM_Model, table: Dict[int, str], ids: List[int],
             check: Callable[[str], str], stops: List[str]) -> str:
    """Generate one value, one token at a time.

    Tokens are tried from the highest score down; the first one the
    rules allow is taken (same as setting the others to -infinity).

    Args:
        model: The LLM.
        table: Token id -> text.
        ids: The context so far; chosen tokens are appended to it.
        check: Says if a text is INVALID, PARTIAL or COMPLETE.
        stops: Characters that end the value, e.g. '"' or ','.

    Returns:
        The generated text, without the stop character.
    """
    out = ""
    for _ in range(MAX_TOKENS):
        scores = np.array(model.get_logits_from_input_ids(ids))
        for tok in np.argsort(-scores):
            text = table.get(int(tok))
            if text is None:
                continue
            is_stop = any(text.startswith(s) for s in stops)
            if is_stop and check(out) == COMPLETE:
                return out
            if check(out + text) != INVALID:
                ids.append(int(tok))
                out += text
                break
    return out

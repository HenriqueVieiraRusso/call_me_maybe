"""Constrained decoding: masked argmax over the model's vocabulary."""

import json
from typing import Callable, Dict, List

import numpy as np
from llm_sdk import Small_LLM_Model

INVALID, PARTIAL, COMPLETE = "invalid", "partial", "complete"
MAX_TOKENS = 100


def encode(model: Small_LLM_Model, text: str) -> List[int]:
    """Encode text into a plain list of token ids."""
    ids: List[int] = model.encode(text)[0].tolist()
    return ids


def build_table(model: Small_LLM_Model) -> Dict[int, str]:
    """Map every usable token id to its real text (built once)."""
    with open(model.get_path_to_vocab_file(), encoding="utf-8") as f:
        ids = json.load(f).values()
    table = {i: model.decode([i]) for i in ids}
    return {i: s for i, s in table.items() if s and "�" not in s}


def generate(model: Small_LLM_Model, table: Dict[int, str], ids: List[int],
             check: Callable[[str], str], stops: List[str]) -> str:
    """Generate text token by token, allowing only valid continuations.

    check(text) says if text is INVALID, a PARTIAL value or a COMPLETE one.
    Tokens are tried from the highest logit down and the first allowed one
    is taken, which is the same as a masked argmax. A token is allowed if
    the new text is not INVALID. A stop token ends the value, but only if
    the text is COMPLETE; it is not added to ids (the caller forces the
    text that follows).
    """
    out = ""
    for _ in range(MAX_TOKENS):
        logits = np.array(model.get_logits_from_input_ids(ids))
        for tok in np.argsort(-logits):
            text = table.get(int(tok))
            if text is None:
                continue
            if any(text.startswith(s) for s in stops) and check(out) == COMPLETE:
                return out
            if check(out + text) != INVALID:
                ids.append(int(tok))
                out += text
                break
        else:
            raise ValueError("no valid token available")
    return out

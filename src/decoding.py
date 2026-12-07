"""Constrained decoding: the rules for each value and the decoding loop."""

import json
import re
from typing import Dict, List

import numpy as np
from llm_sdk import Small_LLM_Model

INVALID, PARTIAL, COMPLETE = "invalid", "partial", "complete"
MAX_TOKENS = 100
NOT_QUOTED = ["number", "integer", "boolean"]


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
    return {i: s for i, s in table.items() if s and "\ufffd" not in s}


def check_choice(text: str, choices: List[str]) -> str:
    """Text must be one of the choices, or the start of one.

    Args:
        text: The text generated so far.
        choices: The allowed values.

    Returns:
        COMPLETE, PARTIAL or INVALID.
    """
    if text in choices:
        return COMPLETE
    if any(c.startswith(text) for c in choices):
        return PARTIAL
    return INVALID


def check_number(text: str, integer: bool) -> str:
    """Text must be a number (without a dot if integer).

    Args:
        text: The text generated so far.
        integer: True if the number must be an integer.

    Returns:
        COMPLETE, PARTIAL or INVALID.
    """
    if integer:
        whole = r"-?\d+"
        start = r"-?\d*"
    else:
        whole = r"-?\d+(\.\d+)?"
        start = r"-?(\d+\.?)?"
    if re.fullmatch(whole, text):
        return COMPLETE
    if re.fullmatch(start, text):
        return PARTIAL
    return INVALID


def check_string(text: str) -> str:
    """Text can be anything except a double quote (it ends the string).

    Args:
        text: The text generated so far.

    Returns:
        COMPLETE, or INVALID if the text contains a double quote.
    """
    if '"' in text:
        return INVALID
    return COMPLETE


def check(kind: str, text: str, choices: List[str]) -> str:
    """Apply the rule that matches the kind of value being written.

    Args:
        kind: "choice" for a fixed list of values, otherwise a type.
        text: The text generated so far.
        choices: The allowed values (only used when kind is "choice").

    Returns:
        COMPLETE, PARTIAL or INVALID.
    """
    if kind == "choice":
        return check_choice(text, choices)
    if kind == "boolean":
        return check_choice(text, ["true", "false"])
    if kind == "integer":
        return check_number(text, True)
    if kind == "number":
        return check_number(text, False)
    return check_string(text)


def generate(model: Small_LLM_Model, table: Dict[int, str], ids: List[int],
             kind: str, choices: List[str]) -> str:
    """Generate one value, one token at a time.

    At each step, every token the rules forbid gets a score of
    -infinity, then the token with the highest score is taken.

    Args:
        model: The LLM.
        table: Token id -> text.
        ids: The context so far; chosen tokens are appended to it.
        kind: "choice" for a fixed list of values, otherwise a type.
        choices: The allowed values (only used when kind is "choice").

    Returns:
        The generated text, without the character that ends it.
    """
    stops = [",", "}"] if kind in NOT_QUOTED else ['"']
    out = ""
    for _ in range(MAX_TOKENS):
        scores = np.array(model.get_logits_from_input_ids(ids))
        for tok in range(len(scores)):
            text = table.get(tok)
            if text is None:
                scores[tok] = -np.inf
            elif any(text.startswith(s) for s in stops):
                if check(kind, out, choices) != COMPLETE:
                    scores[tok] = -np.inf
            elif check(kind, out + text, choices) == INVALID:
                scores[tok] = -np.inf
        best = int(np.argmax(scores))
        if scores[best] == -np.inf:
            break
        text = table[best]
        if any(text.startswith(s) for s in stops):
            return out
        ids.append(best)
        out += text
    return out

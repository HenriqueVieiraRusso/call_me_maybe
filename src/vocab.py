"""Vocabulary lookups used to guide constrained decoding."""

import json
from typing import Dict, List, Set

from llm_sdk import Small_LLM_Model
from pydantic import BaseModel


class Vocab(BaseModel):
    """Token id lookups built once from the model's vocabulary."""

    id_to_str: Dict[int, str]
    digit_ids: Set[int]
    string_ids: Set[int]
    quote_id: int
    comma_id: int
    dot_id: int
    minus_id: int
    close_brace_id: int


def encode(model: Small_LLM_Model, text: str) -> List[int]:
    """Encode text into a plain list of token ids."""
    ids: List[int] = model.encode(text)[0].tolist()
    return ids


def _single_token(model: Small_LLM_Model, text: str) -> int:
    """Return the id of text, which must be exactly one token."""
    ids = encode(model, text)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is not a single token: {ids}")
    return ids[0]


def build_vocab(model: Small_LLM_Model) -> Vocab:
    """Build the Vocab from the model's vocabulary file."""
    with open(model.get_path_to_vocab_file(), encoding="utf-8") as f:
        raw: Dict[str, int] = json.load(f)

    id_to_str = {
        token_id: token.replace("Ġ", " ").replace("Ċ", "\n")
        for token, token_id in raw.items()
    }
    digits = set("0123456789")

    return Vocab(
        id_to_str=id_to_str,
        digit_ids={i for i, s in id_to_str.items() if s in digits},
        string_ids={i for i, s in id_to_str.items()
                    if s and '"' not in s},
        quote_id=_single_token(model, '"'),
        comma_id=_single_token(model, ","),
        dot_id=_single_token(model, "."),
        minus_id=_single_token(model, "-"),
        close_brace_id=_single_token(model, "}"),
    )

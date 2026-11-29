"""Constrained decoding: turns a request into a function call."""

import re
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel

from llm_sdk import Small_LLM_Model

PREFIX = re.compile(r"-?\d*\.?\d*")  # can still grow into a number
DONE = re.compile(r"-?\d+(\.\d+)?")  # is a finished number


class Param(BaseModel):
    """Type of one parameter or return value."""

    type: str


class Function(BaseModel):
    """One entry of functions_definition.json."""

    name: str
    description: str
    parameters: dict[str, Param]
    returns: Param


def build_prompt(request: str, funcs: list[Function]) -> str:
    """Describe the functions and open the JSON answer."""
    sigs = []
    for f in funcs:
        args = ", ".join(f"{k}: {v.type}" for k, v in f.parameters.items())
        sigs.append(f"- {f.name}({args}): {f.description}")
    return (
        "Pick the function that answers the request and fill its "
        "arguments. Strings are written raw (regexes like \\d+ or "
        "[aeiou]).\n\nFunctions:\n" + "\n".join(sigs)
        + f"\n\nRequest: {request}\n" + 'Answer: {"name": "'
    )


def build_decoder(
    model: Small_LLM_Model, funcs: list[Function]
) -> Callable[[str], dict[str, Any]]:
    """Prepare the token table once and return a request decoder."""
    size = len(model.get_logits_from_input_ids(model.encode("a")[0].tolist()))
    texts = [model.decode([i]) for i in range(size)]
    texts = ["" if "\ufffd" in t else t for t in texts]
    by_text: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        if t:
            by_text.setdefault(t, []).append(i)
    chars = set("0123456789.-")
    num_ids = [i for i, t in enumerate(texts) if t and set(t) <= chars]
    end_ids = [i for i, t in enumerate(texts) if t[:1] in (",", "}")]
    end_set = set(end_ids)
    quote_ids = {i for i, t in enumerate(texts) if t.startswith('"')}
    string_ids = [
        i for i, t in enumerate(texts)
        if t and '"' not in t and t.isprintable()
    ] + list(quote_ids)

    def pick(ids: list[int], allowed: list[int]) -> int:
        """Masked argmax: every token not in `allowed` gets -inf."""
        if not allowed:
            raise ValueError("no valid token to continue with")
        logits = np.array(model.get_logits_from_input_ids(ids))
        mask = np.full(len(logits), -np.inf)
        mask[allowed] = logits[allowed]
        return int(mask.argmax())

    def choose(ids: list[int], options: list[str]) -> str:
        """Let the model write one of `options`, token by token."""
        text = ""
        while text not in options:
            rests = [o[len(text):] for o in options if o.startswith(text)]
            allowed = {
                i for r in rests
                for k in range(1, len(r) + 1)
                for i in by_text.get(r[:k], [])
            }
            best = pick(ids, list(allowed))
            text += texts[best]
            ids.append(best)
        return text

    def number(ids: list[int]) -> float:
        """Let the model write a valid number, then stop on , or }."""
        text = ""
        for _ in range(30):
            allowed = [
                i for i in num_ids if PREFIX.fullmatch(text + texts[i])
            ]
            if DONE.fullmatch(text):
                allowed += end_ids
            best = pick(ids, allowed)
            if best in end_set:
                return float(text)
            text += texts[best]
            ids.append(best)
        raise ValueError("number too long")

    def string(ids: list[int]) -> str:
        """Let the model write text until it chooses a closing quote."""
        text = ""
        for _ in range(100):
            best = pick(ids, string_ids)
            if best in quote_ids:
                break
            text += texts[best]
            ids.append(best)
        return text

    def run(request: str) -> dict[str, Any]:
        """Turn one request into {prompt, name, parameters}."""
        ids = model.encode(build_prompt(request, funcs))[0].tolist()
        name = choose(ids, [f.name + '"' for f in funcs])[:-1]
        func = next(f for f in funcs if f.name == name)
        args: dict[str, Any] = {}
        sep = ', "parameters": {'
        for pname, spec in func.parameters.items():
            quote = '"' if spec.type == "string" else ""
            ids += model.encode(f'{sep}"{pname}": {quote}')[0].tolist()
            if spec.type == "string":
                args[pname] = string(ids)
            elif spec.type == "boolean":
                args[pname] = choose(ids, ["true", "false"]) == "true"
            elif spec.type in ("number", "integer"):
                value = number(ids)
                args[pname] = int(value) if spec.type == "integer" else value
            else:
                raise ValueError(f"unsupported type {spec.type!r}")
            sep = '", ' if spec.type == "string" else ", "
        return {"prompt": request, "name": name, "parameters": args}

    return run

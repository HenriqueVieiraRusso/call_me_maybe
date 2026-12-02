"""Turn one prompt into a function name and typed arguments."""

import json
import re
from typing import Any, Dict, List, Tuple

from llm_sdk import Small_LLM_Model

from .decoding import COMPLETE, INVALID, PARTIAL, encode, generate
from .models import FunctionDefinition


def check_choice(text: str, choices: List[str]) -> str:
    """Text must be one of the choices (or the start of one)."""
    if text in choices:
        return COMPLETE
    if any(c.startswith(text) for c in choices):
        return PARTIAL
    return INVALID


def check_number(text: str, integer: bool) -> str:
    """Text must be a JSON number (no dot if integer)."""
    whole = r"-?\d+" if integer else r"-?\d+(\.\d+)?"
    start = r"-?\d*" if integer else r"-?(\d+\.?)?"
    if re.fullmatch(whole, text):
        return COMPLETE
    if re.fullmatch(start, text):
        return PARTIAL
    return INVALID


def check_string(text: str) -> str:
    """Text must be the inside of a valid JSON string."""
    try:
        json.loads('"' + text + '"')
        return COMPLETE
    except json.JSONDecodeError:
        if re.search(r'\\(u[0-9a-fA-F]{0,3})?$', text):
            return PARTIAL          # escape not finished yet
        return INVALID


def build_prompt(prompt: str, functions: List[FunctionDefinition]) -> str:
    """Describe the functions, then the request, then open the answer."""
    lines = ["Choose the function that fulfils the request and give "
             "its arguments.", "Functions:"]
    for f in functions:
        params = ", ".join(f"{n}: {p.type}" for n, p in f.parameters.items())
        lines.append(f"- {f.name}({params}): {f.description}")
    lines += [f"Request: {prompt}", 'Call: {"name": "']
    return "\n".join(lines)


def read_value(model: Small_LLM_Model, table: Dict[int, str],
               ids: List[int], kind: str) -> Any:
    """Generate one argument value of the given type."""
    if kind == "string":
        return generate(model, table, ids, check_string, ['"'])
    if kind == "boolean":
        text = generate(model, table, ids,
                        lambda t: check_choice(t, ["true", "false"]),
                        [",", "}"])
        return text == "true"
    text = generate(model, table, ids,
                    lambda t: check_number(t, kind == "integer"),
                    [",", "}"])
    if kind == "string":
        return json.loads('"' + generate(...) + '"')


def call_function(model: Small_LLM_Model, table: Dict[int, str],
                  functions: List[FunctionDefinition],
                  prompt: str) -> Tuple[str, Dict[str, Any]]:
    """Return the chosen function name and its arguments."""
    ids = encode(model, build_prompt(prompt, functions))
    names = [f.name for f in functions]
    name = generate(model, table, ids, lambda t: check_choice(t, names),
                    ['"'])
    function = functions[names.index(name)]

    params: Dict[str, Any] = {}
    forced = '", "parameters": {'
    for pname, spec in function.parameters.items():
        is_string = spec.type == "string"
        forced += json.dumps(pname) + ": " + ('"' if is_string else "")
        ids += encode(model, forced)
        params[pname] = read_value(model, table, ids, spec.type)
        forced = ('"' if is_string else "") + ", "
    return name, params

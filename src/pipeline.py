"""Turn one prompt into a function name and its arguments."""

import json
import re
from typing import Any, Dict, List, Tuple

from llm_sdk import Small_LLM_Model

from .decoding import COMPLETE, INVALID, PARTIAL, encode, generate
from .models import FunctionDefinition

NOT_QUOTED = ["number", "integer", "boolean"]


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
    whole = r"-?\d+" if integer else r"-?\d+(\.\d+)?"
    start = r"-?\d*" if integer else r"-?(\d+\.?)?"
    if re.fullmatch(whole, text):
        return COMPLETE
    if re.fullmatch(start, text):
        return PARTIAL
    return INVALID


def is_json_string(text: str) -> bool:
    """Return True if text is valid between the quotes of a JSON string.

    Args:
        text: The text to test.

    Returns:
        True if json.loads accepts it inside quotes.
    """
    try:
        json.loads('"' + text + '"')
        return True
    except ValueError:
        return False


def check_string(text: str) -> str:
    """Text must be the inside of a JSON string.

    Args:
        text: The text generated so far.

    Returns:
        COMPLETE, PARTIAL (an escape like \\ or \\u12 is unfinished)
        or INVALID.
    """
    if is_json_string(text):
        return COMPLETE
    if is_json_string(text + "n") or is_json_string(text + "0000"):
        return PARTIAL
    return INVALID


def build_prompt(prompt: str, functions: List[FunctionDefinition]) -> str:
    """List the functions, then the request, then open the answer.

    Args:
        prompt: The user's request.
        functions: The available functions.

    Returns:
        The text given to the model.
    """
    lines = ["Choose the function that fulfils the request and give "
             "its arguments.", "Functions:"]
    for f in functions:
        params = ", ".join(f"{n}: {p.type}" for n, p in f.parameters.items())
        lines.append(f"- {f.name}({params}): {f.description}")
    lines.append(f"Request: {json.dumps(prompt)}")
    lines.append('Call: {"name": "')
    return "\n".join(lines)


def read_value(model: Small_LLM_Model, table: Dict[int, str],
               ids: List[int], kind: str) -> Any:
    """Generate one argument value of the given type.

    Args:
        model: The LLM.
        table: Token id -> text.
        ids: The context so far (extended in place).
        kind: The parameter type from the definitions file.

    Returns:
        The value as a Python bool, int, float or str.
    """
    if kind == "boolean":
        text = generate(model, table, ids,
                        lambda t: check_choice(t, ["true", "false"]),
                        [",", "}"])
        return text == "true"
    if kind == "integer":
        text = generate(model, table, ids,
                        lambda t: check_number(t, True), [",", "}"])
        return int(text)
    if kind == "number":
        text = generate(model, table, ids,
                        lambda t: check_number(t, False), [",", "}"])
        return float(text)
    text = generate(model, table, ids, check_string, ['"'])
    return json.loads('"' + text + '"')


def call_function(model: Small_LLM_Model, table: Dict[int, str],
                  functions: List[FunctionDefinition],
                  prompt: str) -> Tuple[str, Dict[str, Any]]:
    """Choose a function and generate its arguments.

    Args:
        model: The LLM.
        table: Token id -> text.
        functions: The available functions.
        prompt: The user's request.

    Returns:
        The function name and a dict of its arguments.
    """
    ids = encode(model, build_prompt(prompt, functions))
    names = [f.name for f in functions]
    name = generate(model, table, ids, lambda t: check_choice(t, names),
                    ['"'])
    function = functions[names.index(name)]

    params: Dict[str, Any] = {}
    forced = '", "parameters": {'
    for pname, spec in function.parameters.items():
        quote = "" if spec.type in NOT_QUOTED else '"'
        forced += json.dumps(pname) + ": " + quote
        ids += encode(model, forced)
        params[pname] = read_value(model, table, ids, spec.type)
        forced = quote + ", "
    return name, params

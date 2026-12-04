"""Turn one prompt into a function name and its arguments."""

import json
from typing import Any, Dict, List, Tuple

from llm_sdk import Small_LLM_Model

from .decoding import NOT_QUOTED, encode, generate
from .models import FunctionDefinition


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
    lines.append(f"Request: {prompt}")
    lines.append('Call: {"name": "')
    return "\n".join(lines)


def convert(kind: str, text: str) -> Any:
    """Turn the generated text into a Python value of the right type.

    Args:
        kind: The parameter type from the definitions file.
        text: The generated text.

    Returns:
        A bool, int, float or str.
    """
    if kind == "boolean":
        return text == "true"
    if kind == "integer":
        return int(text)
    if kind == "number":
        return float(text)
    return text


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
    name = generate(model, table, ids, "choice", names)
    function = functions[names.index(name)]

    params: Dict[str, Any] = {}
    forced = '", "parameters": {'
    for pname, spec in function.parameters.items():
        quote = "" if spec.type in NOT_QUOTED else '"'
        forced += json.dumps(pname) + ": " + quote
        ids += encode(model, forced)
        if spec.enum and spec.type == "string":
            text = generate(model, table, ids, "choice", spec.enum)
        else:
            text = generate(model, table, ids, spec.type, [])
        params[pname] = convert(spec.type, text)
        forced = quote + ", "
    return name, params

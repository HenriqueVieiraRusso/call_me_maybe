"""Entry point: uv run python -m src."""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

from llm_sdk import Small_LLM_Model

from .decoding import build_table
from .loaders import load_functions, load_prompts
from .models import FunctionDefinition
from .pipeline import call_function

DEFAULTS: Dict[str, Any] = {"number": 0.0, "integer": 0, "boolean": False}


def fallback(function: FunctionDefinition) -> Dict[str, Any]:
    """Build default arguments, used only if decoding fails.

    Args:
        function: The function to build arguments for.

    Returns:
        A dict with a default value for every parameter.
    """
    return {n: DEFAULTS.get(p.type, "")
            for n, p in function.parameters.items()}


def main() -> None:
    """Read the inputs, call the model for each prompt, write the output."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_calls.json")
    args = parser.parse_args()

    functions = load_functions(args.functions_definition)
    prompts = load_prompts(args.input)
    print(f"{len(functions)} functions, {len(prompts)} prompts")

    results: List[Dict[str, Any]] = []
    if prompts:
        try:
            model = Small_LLM_Model()
            table = build_table(model)
        except Exception as e:
            sys.exit(f"Error: cannot load the model: {e}")
        for p in prompts:
            try:
                name, params = call_function(model, table, functions,
                                             p.prompt)
            except Exception as e:
                print(f"Warning: {p.prompt!r}: {e}", file=sys.stderr)
                name, params = functions[0].name, fallback(functions[0])
            results.append({"prompt": p.prompt, "name": name,
                            "parameters": params})

    try:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
    except OSError as e:
        sys.exit(f"Error: cannot write {args.output}: {e}")
    print(f"Wrote {len(results)} calls to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nInterrupted.")

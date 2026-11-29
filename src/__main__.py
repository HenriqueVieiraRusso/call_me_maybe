"""Command line entry point."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter

from llm_sdk import Small_LLM_Model
from src.decoder import Function, build_decoder


class Prompt(BaseModel):
    """One entry of function_calling_tests.json."""

    prompt: str


def load(path: str, item: Any) -> list[Any]:
    """Read and validate a JSON file holding a list of `item`."""
    text = Path(path).read_text(encoding="utf-8")
    return TypeAdapter(list[item]).validate_json(text)


def main() -> None:
    """Read inputs, decode every prompt, write the output file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--functions_definition",
                    default="data/input/functions_definition.json")
    ap.add_argument("--input",
                    default="data/input/function_calling_tests.json")
    ap.add_argument("--output", default="data/output/function_calls.json")
    a = ap.parse_args()
    try:
        funcs = load(a.functions_definition, Function)
        prompts = load(a.input, Prompt)
        decode = build_decoder(Small_LLM_Model(), funcs)
        results = []
        for p in prompts:
            try:
                results.append(decode(p.prompt))
            except ValueError as err:
                print(f"Skipped {p.prompt!r}: {err}", file=sys.stderr)
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        with open(a.output, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)
    except (OSError, ValueError, RuntimeError) as err:
        sys.exit(f"Error: {err}")


if __name__ == "__main__":
    main()

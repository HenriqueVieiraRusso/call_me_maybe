"""Entry point: python -m src."""

import argparse

from .loaders import load_functions, load_prompts


def main() -> None:
    """Parse arguments and run the function-calling pipeline."""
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


if __name__ == "__main__":
    main()

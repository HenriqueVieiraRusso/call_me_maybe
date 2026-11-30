"""Loading and validating the input files."""

import json
import sys
from typing import Any, List

from pydantic import ValidationError

from .models import FunctionDefinition, PromptInput


def _read_json_array(path: str) -> List[Any]:
    """Read a JSON file that must contain a top-level array."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        sys.exit(f"Error: file not found: {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"Error: invalid JSON in {path}: {e}")
    except (OSError, UnicodeDecodeError) as e:
        sys.exit(f"Error: cannot read {path}: {e}")
    if not isinstance(data, list):
        sys.exit(f"Error: {path} must contain a JSON array")
    return data


def load_functions(path: str) -> List[FunctionDefinition]:
    """Load and validate the function definitions."""
    try:
        functions = [FunctionDefinition.model_validate(x)
                     for x in _read_json_array(path)]
    except ValidationError as e:
        sys.exit(f"Error: bad function definition in {path}:\n{e}")
    if not functions:
        sys.exit(f"Error: {path} defines no functions")
    return functions


def load_prompts(path: str) -> List[PromptInput]:
    """Load and validate the prompts (an empty list is allowed)."""
    try:
        return [PromptInput.model_validate(x)
                for x in _read_json_array(path)]
    except ValidationError as e:
        sys.exit(f"Error: bad prompt entry in {path}:\n{e}")

"""Pydantic models for the input files."""

from typing import Dict

from pydantic import BaseModel


class ParameterSpec(BaseModel):
    """Type of one function parameter, e.g. "number" or "string"."""

    type: str


class FunctionDefinition(BaseModel):
    """One entry of functions_definition.json."""

    name: str
    description: str
    parameters: Dict[str, ParameterSpec]
    returns: ParameterSpec


class PromptInput(BaseModel):
    """One entry of function_calling_tests.json."""

    prompt: str

"""Pydantic models for the input files."""

from typing import Dict, Literal

from pydantic import BaseModel

ParamType = Literal["number", "integer", "string", "boolean"]


class ParameterSpec(BaseModel):
    """Type of a single function parameter."""

    type: ParamType


class ReturnSpec(BaseModel):
    """Type of a function's return value."""

    type: str


class FunctionDefinition(BaseModel):
    """One entry of functions_definition.json."""

    name: str
    description: str
    parameters: Dict[str, ParameterSpec]
    returns: ReturnSpec


class PromptInput(BaseModel):
    """One entry of function_calling_tests.json."""

    prompt: str

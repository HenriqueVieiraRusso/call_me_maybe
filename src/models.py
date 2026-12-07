"""Pydantic models for the input files."""

from typing import Dict, List, Optional, Literal

from pydantic import BaseModel


ParamType = Literal["number", "integer", "string", "boolean"]


class ParameterSpec(BaseModel):
    """Type description of a single function parameter."""

    type: ParamType
    enum: Optional[List[str]] = None


class FunctionDefinition(BaseModel):
    """One entry of functions_definition.json."""

    name: str
    description: str
    parameters: Dict[str, ParameterSpec]
    returns: ParameterSpec


class PromptInput(BaseModel):
    """One entry of function_calling_tests.json."""

    prompt: str

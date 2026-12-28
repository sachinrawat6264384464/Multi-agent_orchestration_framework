"""Abstract tool interface and validated tool execution schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


class ToolMetadata(BaseModel):
    """Metadata describing a registered tool and its security policy."""

    name: str
    description: str
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=1, ge=0, le=10)
    requires_approval: bool = False
    allowed_roles: list[str] = Field(default_factory=list)


class ToolInvocationResult(BaseModel):
    """Standardized envelope returned by tool executions."""

    tool_name: str
    success: bool
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    duration_ms: float = 0.0


class BaseTool(ABC, Generic[InputT, OutputT]):
    """Abstract base interface for extensible AgentFlow tools."""

    name: str
    description: str
    input_schema: type[InputT]
    output_schema: type[OutputT]
    timeout_seconds: float = 30.0
    max_retries: int = 1
    requires_approval: bool = False
    allowed_roles: tuple[str, ...] = ()

    def metadata(self) -> ToolMetadata:
        """Return metadata for discovery and permission enforcement."""
        return ToolMetadata(
            name=self.name,
            description=self.description,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            requires_approval=self.requires_approval,
            allowed_roles=list(self.allowed_roles),
        )

    def validate_input(self, raw_input: dict[str, Any] | InputT) -> InputT:
        """Validate raw tool arguments against `input_schema`."""
        if isinstance(raw_input, self.input_schema):
            return raw_input
        return self.input_schema.model_validate(raw_input)

    def validate_output(self, raw_output: dict[str, Any] | OutputT) -> OutputT:
        """Validate tool output against `output_schema`."""
        if isinstance(raw_output, self.output_schema):
            return raw_output
        return self.output_schema.model_validate(raw_output)

    @abstractmethod
    async def run(self, validated_input: InputT) -> OutputT:
        """Execute the tool with validated input and return validated output."""

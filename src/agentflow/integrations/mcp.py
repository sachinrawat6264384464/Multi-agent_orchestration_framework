"""Adapter layer for integrating future Model Context Protocol (MCP) tools."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agentflow.tools.base import BaseTool


@runtime_checkable
class MCPClientProtocol(Protocol):
    """Minimal async protocol expected from an MCP client implementation."""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke an MCP server tool and return structured JSON output."""


class MCPGenericInput(BaseModel):
    """Generic validated payload wrapper for adapted MCP tools."""

    arguments: dict[str, Any] = Field(default_factory=dict)


class MCPGenericOutput(BaseModel):
    """Generic validated response wrapper for adapted MCP tools."""

    result: dict[str, Any] = Field(default_factory=dict)


class MCPToolAdapter(BaseTool[MCPGenericInput, MCPGenericOutput]):
    """Wraps an external MCP server tool as a permission-checked `BaseTool`."""

    input_schema = MCPGenericInput
    output_schema = MCPGenericOutput

    def __init__(
        self,
        *,
        name: str,
        description: str,
        client: MCPClientProtocol,
        remote_tool_name: str | None = None,
        allowed_roles: tuple[str, ...] = (),
        requires_approval: bool = True,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.name = name
        self.description = description
        self._client = client
        self._remote_tool_name = remote_tool_name or name
        self.allowed_roles = allowed_roles
        self.requires_approval = requires_approval
        self.timeout_seconds = timeout_seconds

    async def run(self, validated_input: MCPGenericInput) -> MCPGenericOutput:
        raw = await self._client.call_tool(self._remote_tool_name, validated_input.arguments)
        return MCPGenericOutput(result=dict(raw))

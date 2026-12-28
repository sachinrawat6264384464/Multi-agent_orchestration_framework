"""Extensible ToolRegistry with permissions, validation, timeouts, retries, and logging."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError as PydanticValidationError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from agentflow.database.repositories import ExecutionLogRepository
from agentflow.exceptions import (
    ApprovalRequiredError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolPermissionError,
    ValidationError,
    is_retryable_exception,
)
from agentflow.observability import get_logger
from agentflow.tools.base import BaseTool, ToolInvocationResult, ToolMetadata

if TYPE_CHECKING:
    from uuid import UUID

    from agentflow.database.connection import DatabaseManager

_logger = get_logger(__name__)


class ToolRegistry:
    """Registry managing tool discovery, RBAC permission checks, and safe execution."""

    def __init__(self, *, db_manager: DatabaseManager | None = None) -> None:
        self._tools: dict[str, BaseTool[Any, Any]] = {}
        self._db = db_manager

    def register(self, tool: BaseTool[Any, Any], *, overwrite: bool = False) -> None:
        """Register a tool instance under its unique name."""
        if not overwrite and tool.name in self._tools:
            raise ValidationError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        """Remove a tool from the registry if present."""
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> BaseTool[Any, Any]:
        """Look up a registered tool by name or raise `ToolNotFoundError`."""
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFoundError(f"Tool '{name}' is not registered.")
        return tool

    def list_tools(self, *, role: str | None = None) -> list[ToolMetadata]:
        """Discover registered tools, optionally filtered by agent role."""
        metas: list[ToolMetadata] = []
        for tool in self._tools.values():
            if role is None or not tool.allowed_roles or role in tool.allowed_roles:
                metas.append(tool.metadata())
        return metas

    async def execute(
        self,
        name: str,
        raw_input: dict[str, Any],
        *,
        agent_name: str,
        agent_role: str | None = None,
        workflow_id: UUID | None = None,
        approved: bool = False,
        allowed_tools: tuple[str, ...] | None = None,
    ) -> ToolInvocationResult:
        """Validate, authorize, and execute a registered tool with timeout and retries."""
        tool = self.get(name)
        self._check_permissions(
            tool,
            agent_name=agent_name,
            agent_role=agent_role,
            allowed_tools=allowed_tools,
            approved=approved,
        )

        try:
            validated_input = tool.validate_input(raw_input)
        except PydanticValidationError as exc:
            raise ValidationError(
                f"Invalid input for tool '{name}': {exc}",
                cause=exc,
            ) from exc

        start = time.perf_counter()
        attempts = max(1, tool.max_retries + 1)

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(attempts),
                wait=wait_exponential(multiplier=0.2, min=0.1, max=2.0),
                retry=retry_if_exception(is_retryable_exception),
                reraise=True,
            ):
                with attempt:
                    raw_output = await asyncio.wait_for(
                        tool.run(validated_input),
                        timeout=tool.timeout_seconds,
                    )
        except TimeoutError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            await self._record_execution(
                workflow_id=workflow_id,
                agent_name=agent_name,
                tool_name=name,
                status="timeout",
                input_args=raw_input,
                error_message="Tool execution timed out",
                duration_ms=duration_ms,
            )
            raise ToolExecutionError(
                f"Tool '{name}' timed out after {tool.timeout_seconds}s",
                retryable=True,
                cause=exc,
            ) from exc
        except (ToolPermissionError, ApprovalRequiredError, ValidationError):
            raise
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            await self._record_execution(
                workflow_id=workflow_id,
                agent_name=agent_name,
                tool_name=name,
                status="failed",
                input_args=raw_input,
                error_message=str(exc),
                duration_ms=duration_ms,
            )
            if isinstance(exc, ToolExecutionError):
                raise
            raise ToolExecutionError(
                f"Tool '{name}' failed: {exc}",
                retryable=is_retryable_exception(exc),
                cause=exc,
            ) from exc

        duration_ms = (time.perf_counter() - start) * 1000.0
        validated_output = tool.validate_output(raw_output)
        output_dict = validated_output.model_dump()

        await self._record_execution(
            workflow_id=workflow_id,
            agent_name=agent_name,
            tool_name=name,
            status="success",
            input_args=raw_input,
            output_payload=output_dict,
            duration_ms=duration_ms,
        )
        _logger.info(
            "tool_executed",
            tool_name=name,
            agent_name=agent_name,
            duration_ms=round(duration_ms, 2),
        )
        return ToolInvocationResult(
            tool_name=name,
            success=True,
            output=output_dict,
            duration_ms=duration_ms,
        )

    def _check_permissions(
        self,
        tool: BaseTool[Any, Any],
        *,
        agent_name: str,
        agent_role: str | None,
        allowed_tools: tuple[str, ...] | None,
        approved: bool,
    ) -> None:
        if allowed_tools is not None and tool.name not in allowed_tools:
            raise ToolPermissionError(
                f"Agent '{agent_name}' is not permitted to use tool '{tool.name}'."
            )
        if tool.allowed_roles:
            effective_role = agent_role or agent_name
            if effective_role not in tool.allowed_roles:
                raise ToolPermissionError(
                    f"Role '{effective_role}' is not authorized for tool '{tool.name}'."
                )
        if tool.requires_approval and not approved:
            raise ApprovalRequiredError(
                f"Tool '{tool.name}' requires explicit human approval."
            )

    async def _record_execution(
        self,
        *,
        workflow_id: UUID | None,
        agent_name: str,
        tool_name: str,
        status: str,
        input_args: dict[str, Any],
        output_payload: dict[str, Any] | None = None,
        error_message: str | None = None,
        duration_ms: float = 0.0,
    ) -> None:
        if self._db is None:
            return
        async with self._db.session() as session:
            repo = ExecutionLogRepository(session)
            await repo.record_tool_execution(
                workflow_id=workflow_id,
                agent_name=agent_name,
                tool_name=tool_name,
                status=status,
                input_args=input_args,
                output_payload=output_payload,
                error_message=error_message,
                duration_ms=duration_ms,
            )

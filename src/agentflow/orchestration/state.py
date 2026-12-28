"""Typed LangGraph state schema, reducers, and transition helpers."""

from __future__ import annotations

import operator
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, TypedDict
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from agentflow.observability import new_correlation_id


class ExecutionStatus(StrEnum):
    """Lifecycle status of an orchestrated workflow."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ApprovalStatus(StrEnum):
    """Human-in-the-loop approval states."""

    NONE = "none"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


def _merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Non-mutating reducer that merges dictionaries across parallel branches."""
    merged: dict[str, Any] = dict(left or {})
    if right:
        merged.update(right)
    return merged


def _merge_unique_list(left: list[str] | None, right: list[str] | None) -> list[str]:
    """Non-mutating reducer preserving insertion order while deduplicating IDs."""
    seen: set[str] = set()
    result: list[str] = []
    for item in [*(left or []), *(right or [])]:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _last_value(_left: str | None, right: str | None) -> str | None:
    """Reducer accepting the latest non-None value across concurrent branches."""
    return right if right is not None else _left


class WorkflowRunResult(BaseModel):
    """Typed public result returned by `AgentFlow.run` and `AgentFlow.resume`."""

    workflow_id: str
    task_id: str
    status: ExecutionStatus
    approval_status: ApprovalStatus = ApprovalStatus.NONE
    final_response: dict[str, Any] | None = None
    agent_outputs: dict[str, Any] = Field(default_factory=dict)
    review_results: list[dict[str, Any]] = Field(default_factory=list)
    error_details: dict[str, Any] | None = None
    retry_count: int = 0
    iteration_count: int = 0
    timestamps: dict[str, str] = Field(default_factory=dict)


class AgentState(TypedDict, total=False):
    """Centralized typed LangGraph state for multi-agent orchestration."""

    workflow_id: str
    task_id: str
    correlation_id: str
    user_input: str
    task_description: str
    context_data: dict[str, Any]

    execution_plan: dict[str, Any] | None
    subtasks: list[dict[str, Any]]
    pending_subtasks: list[str]
    completed_subtasks: Annotated[list[str], _merge_unique_list]
    approved_subtasks: Annotated[list[str], _merge_unique_list]

    current_agent: Annotated[str | None, _last_value]
    current_subtask: dict[str, Any] | None
    assigned_agents: list[str]

    agent_outputs: Annotated[dict[str, Any], _merge_dicts]
    intermediate_messages: Annotated[list[dict[str, Any]], operator.add]
    execution_history: Annotated[list[dict[str, Any]], operator.add]
    tool_results: Annotated[list[dict[str, Any]], operator.add]
    review_results: Annotated[list[dict[str, Any]], operator.add]
    subtask_errors: Annotated[list[dict[str, Any]], operator.add]
    pending_approvals: Annotated[list[dict[str, Any]], operator.add]

    retry_count: int
    iteration_count: int
    error_details: dict[str, Any] | None
    approval_status: str
    approval_request: dict[str, Any] | None
    final_response: dict[str, Any] | None
    execution_status: str
    timestamps: Annotated[dict[str, str], _merge_dicts]
    cancelled: bool


def utc_iso_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def create_initial_state(
    user_input: str,
    *,
    workflow_id: UUID | str | None = None,
    task_id: str | None = None,
    correlation_id: str | None = None,
    context_data: dict[str, Any] | None = None,
) -> AgentState:
    """Create a validated initial `AgentState` dictionary."""
    if not user_input or not user_input.strip():
        raise ValueError("user_input must be a non-empty string")

    resolved_wf_id = str(workflow_id or uuid4())
    resolved_task_id = task_id or f"task_{resolved_wf_id[:8]}"
    resolved_corr_id = correlation_id or new_correlation_id()

    return AgentState(
        workflow_id=resolved_wf_id,
        task_id=resolved_task_id,
        correlation_id=resolved_corr_id,
        user_input=user_input.strip(),
        task_description=user_input.strip(),
        context_data=dict(context_data or {}),
        execution_plan=None,
        subtasks=[],
        pending_subtasks=[],
        completed_subtasks=[],
        approved_subtasks=[],
        current_agent=None,
        current_subtask=None,
        assigned_agents=[],
        agent_outputs={},
        intermediate_messages=[],
        execution_history=[],
        tool_results=[],
        review_results=[],
        subtask_errors=[],
        pending_approvals=[],
        retry_count=0,
        iteration_count=0,
        error_details=None,
        approval_status=ApprovalStatus.NONE.value,
        approval_request=None,
        final_response=None,
        execution_status=ExecutionStatus.PENDING.value,
        timestamps={"created_at": utc_iso_now()},
        cancelled=False,
    )


def build_transition_record(
    node: str,
    *,
    status: str,
    detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an immutable audit entry for `execution_history`."""
    record: dict[str, Any] = {
        "node": node,
        "status": status,
        "timestamp": utc_iso_now(),
    }
    if detail:
        record["detail"] = detail
    return record

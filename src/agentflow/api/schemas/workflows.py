"""Workflow, agent, approval, and health Pydantic API schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class WorkflowCreateRequest(BaseModel):
    """Request payload to create and run a workflow."""

    user_input: str = Field(min_length=1, max_length=32_000)
    task_id: str | None = Field(default=None, max_length=128)
    context_data: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = Field(default=None, max_length=128)


class WorkflowResumeRequest(BaseModel):
    """Request payload to resume an interrupted workflow."""

    resume_payload: dict[str, Any] = Field(default_factory=dict)


class WorkflowResponse(BaseModel):
    """Sanitized workflow state representation returned by API endpoints."""

    id: UUID
    owner_id: UUID | None = None
    task_id: str
    user_input: str
    status: str
    approval_status: str
    execution_plan: dict[str, Any] | None = None
    final_response: dict[str, Any] | None = None
    error_summary: dict[str, Any] | None = None
    retry_count: int
    iteration_count: int
    correlation_id: str | None = None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None
    pending_approval_id: UUID | None = None


class WorkflowListResponse(BaseModel):
    """Paginated list of workflows."""

    items: list[WorkflowResponse]
    total: int
    page: int
    page_size: int


class WorkflowEventResponse(BaseModel):
    """Single persisted workflow event."""

    id: UUID
    workflow_id: UUID
    event_type: str
    node_name: str | None = None
    status: str
    payload: dict[str, Any]
    correlation_id: str | None = None
    created_at: datetime


class AgentResponse(BaseModel):
    """Public metadata for a registered agent."""

    name: str
    role: str
    description: str
    allowed_tools: list[str]


class ApprovalDecisionRequest(BaseModel):
    """Human-in-the-loop approval or rejection decision."""

    approved: bool
    note: str | None = Field(default=None, max_length=2000)


class ApprovalResponse(BaseModel):
    """Approval resolution response including updated workflow state."""

    approval_id: UUID
    workflow_id: UUID
    status: str
    workflow_status: str
    decided_at: datetime | None = None


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str = "ok"
    app: str
    version: str


class ReadinessResponse(BaseModel):
    """Readiness probe response."""

    status: str
    database: str

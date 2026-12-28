"""SQLAlchemy 2.0 ORM models for AgentFlow persistence and checkpointing."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JSONVariant = JSONB().with_variant(JSON(), "sqlite")


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for all AgentFlow database models."""


class TimestampMixin:
    """Shared UTC created_at and updated_at timestamp columns."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        nullable=False,
    )


class UserModel(TimestampMixin, Base):
    """API principal for authentication, RBAC, and workflow ownership."""

    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    username: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="user", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    workflows: Mapped[list[WorkflowModel]] = relationship(back_populates="owner")


class WorkflowModel(TimestampMixin, Base):
    """Top-level workflow execution record."""

    __tablename__ = "workflows"
    __table_args__ = (
        Index("ix_workflows_status_created", "status", "created_at"),
        Index("ix_workflows_owner_created", "owner_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    owner_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    task_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    user_input: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False, index=True)
    approval_status: Mapped[str] = mapped_column(String(32), default="none", nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(128), unique=True, nullable=True, index=True
    )
    execution_plan: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    final_response: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    error_details: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    iteration_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    correlation_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    locked_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    owner: Mapped[UserModel | None] = relationship(back_populates="workflows")
    tasks: Mapped[list[TaskModel]] = relationship(
        back_populates="workflow", cascade="all, delete-orphan"
    )
    events: Mapped[list[WorkflowEventModel]] = relationship(
        back_populates="workflow", cascade="all, delete-orphan"
    )


class TaskModel(TimestampMixin, Base):
    """Structured task created for a workflow."""

    __tablename__ = "tasks"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workflow_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    external_task_id: Mapped[str] = mapped_column(String(128), nullable=False)
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[str] = mapped_column(String(128), default="general_task", nullable=False)
    complexity: Mapped[str] = mapped_column(String(32), default="medium", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)

    workflow: Mapped[WorkflowModel] = relationship(back_populates="tasks")
    subtasks: Mapped[list[SubtaskModel]] = relationship(
        back_populates="task", cascade="all, delete-orphan"
    )


class SubtaskModel(TimestampMixin, Base):
    """Individual subtask delegated to a specialized agent."""

    __tablename__ = "subtasks"
    __table_args__ = (
        UniqueConstraint("task_id", "subtask_key", name="uq_subtasks_task_key"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    task_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tasks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    workflow_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    subtask_key: Mapped[str] = mapped_column(String(64), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    assigned_agent: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dependencies: Mapped[list[str]] = mapped_column(JSONVariant, default=list, nullable=False)
    priority: Mapped[str] = mapped_column(String(32), default="medium", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False, index=True)
    requires_approval: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    output: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    error_details: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)

    task: Mapped[TaskModel] = relationship(back_populates="subtasks")


class AgentModel(TimestampMixin, Base):
    """Registered agent catalog entry."""

    __tablename__ = "agents"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    allowed_tools: Mapped[list[str]] = mapped_column(JSONVariant, default=list, nullable=False)
    config_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONVariant, default=dict, nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class AgentExecutionModel(TimestampMixin, Base):
    """Per-agent execution telemetry and audit trail."""

    __tablename__ = "agent_executions"
    __table_args__ = (
        Index("ix_agent_executions_wf_agent", "workflow_id", "agent_name"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workflow_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    subtask_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    input_payload: Mapped[dict[str, Any]] = mapped_column(JSONVariant, default=dict, nullable=False)
    output_payload: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    error_details: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class AgentMessageModel(TimestampMixin, Base):
    """Persistent agent-to-agent communication log."""

    __tablename__ = "agent_messages"
    __table_args__ = (
        Index("ix_agent_messages_wf_created", "workflow_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workflow_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    message_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    sender_agent: Mapped[str] = mapped_column(String(64), nullable=False)
    receiver_agent: Mapped[str] = mapped_column(String(64), nullable=False)
    task_id: Mapped[str] = mapped_column(String(128), nullable=False)
    message_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    content: Mapped[dict[str, Any]] = mapped_column(JSONVariant, default=dict, nullable=False)
    correlation_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)


class ToolExecutionModel(TimestampMixin, Base):
    """Persistent audit trail of tool invocations."""

    __tablename__ = "tool_executions"
    __table_args__ = (
        Index("ix_tool_executions_wf_tool", "workflow_id", "tool_name"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workflow_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    input_args: Mapped[dict[str, Any]] = mapped_column(JSONVariant, default=dict, nullable=False)
    output_payload: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)


class WorkflowEventModel(TimestampMixin, Base):
    """Lifecycle and state transition events emitted during workflow execution."""

    __tablename__ = "workflow_events"
    __table_args__ = (
        Index("ix_workflow_events_wf_created", "workflow_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workflow_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    node_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONVariant, default=dict, nullable=False)
    correlation_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)

    workflow: Mapped[WorkflowModel] = relationship(back_populates="events")


class WorkflowCheckpointModel(TimestampMixin, Base):
    """PostgreSQL-backed LangGraph state checkpoints and pending superstep writes."""

    __tablename__ = "workflow_checkpoints"
    __table_args__ = (
        UniqueConstraint(
            "thread_id",
            "checkpoint_ns",
            "checkpoint_id",
            name="uq_workflow_checkpoints_thread_ns_id",
        ),
        Index(
            "ix_workflow_checkpoints_thread_ns_created",
            "thread_id",
            "checkpoint_ns",
            "created_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    checkpoint_ns: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    checkpoint_id: Mapped[str] = mapped_column(String(128), nullable=False)
    parent_checkpoint_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    checkpoint_type: Mapped[str] = mapped_column(String(64), nullable=False)
    checkpoint_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    metadata_type: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    channel_versions: Mapped[dict[str, Any]] = mapped_column(
        JSONVariant, default=dict, nullable=False
    )
    pending_writes: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONVariant, default=list, nullable=False
    )


class MemoryEntryModel(TimestampMixin, Base):
    """Persistent short-term, long-term, agent-specific, and shared memory."""

    __tablename__ = "memory_entries"
    __table_args__ = (
        Index("ix_memory_scope_ns_key", "scope", "namespace", "entry_key"),
        Index("ix_memory_wf_scope", "workflow_id", "scope"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workflow_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    scope: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    namespace: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    entry_key: Mapped[str] = mapped_column(String(255), nullable=False)
    value: Mapped[dict[str, Any]] = mapped_column(JSONVariant, default=dict, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONVariant, default=dict, nullable=False)


class ReviewResultModel(TimestampMixin, Base):
    """Stored ReviewerAgent evaluations per workflow iteration."""

    __tablename__ = "review_results"
    __table_args__ = (
        Index("ix_review_results_wf_iter", "workflow_id", "iteration"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workflow_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    iteration: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    approved: Mapped[bool] = mapped_column(Boolean, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    issues: Mapped[list[dict[str, Any]]] = mapped_column(JSONVariant, default=list, nullable=False)
    feedback: Mapped[str] = mapped_column(Text, nullable=False)
    requires_revision: Mapped[bool] = mapped_column(Boolean, nullable=False)
    criteria_scores: Mapped[dict[str, float]] = mapped_column(
        JSONVariant, default=dict, nullable=False
    )


class ApprovalRequestModel(TimestampMixin, Base):
    """Human-in-the-loop approval requests linked to workflows."""

    __tablename__ = "approval_requests"
    __table_args__ = (
        Index("ix_approval_requests_wf_status", "workflow_id", "status"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workflow_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    subtask_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    requested_by_agent: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False, index=True)
    decision_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    decision_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONVariant, default=dict, nullable=False)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

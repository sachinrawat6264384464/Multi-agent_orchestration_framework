"""Repository classes for clean, parameterized database persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select, update

from agentflow.database.models import (
    AgentExecutionModel,
    AgentModel,
    ApprovalRequestModel,
    ReviewResultModel,
    SubtaskModel,
    TaskModel,
    ToolExecutionModel,
    UserModel,
    WorkflowEventModel,
    WorkflowModel,
)
from agentflow.exceptions import ConcurrencyConflictError, NotFoundError

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession


class UserRepository:
    """CRUD operations for API user principals."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        username: str,
        email: str,
        password_hash: str,
        role: str = "user",
    ) -> UserModel:
        user = UserModel(
            username=username,
            email=email,
            password_hash=password_hash,
            role=role,
        )
        self._session.add(user)
        await self._session.flush()
        return user

    async def get_by_id(self, user_id: UUID) -> UserModel | None:
        result = await self._session.execute(select(UserModel).where(UserModel.id == user_id))
        return result.scalar_one_or_none()

    async def get_by_username(self, username: str) -> UserModel | None:
        result = await self._session.execute(
            select(UserModel).where(UserModel.username == username)
        )
        return result.scalar_one_or_none()


class WorkflowRepository:
    """Persistence and concurrency-safe status updates for workflows."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        task_id: str,
        user_input: str,
        workflow_id: UUID | None = None,
        owner_id: UUID | None = None,
        status: str = "pending",
        idempotency_key: str | None = None,
        correlation_id: str | None = None,
    ) -> WorkflowModel:
        wf = WorkflowModel(
            id=workflow_id,
            owner_id=owner_id,
            task_id=task_id,
            user_input=user_input,
            status=status,
            idempotency_key=idempotency_key,
            correlation_id=correlation_id,
        )
        self._session.add(wf)
        await self._session.flush()
        return wf

    async def get_by_id(self, workflow_id: UUID) -> WorkflowModel | None:
        result = await self._session.execute(
            select(WorkflowModel).where(WorkflowModel.id == workflow_id)
        )
        return result.scalar_one_or_none()

    async def get_by_idempotency_key(self, idempotency_key: str) -> WorkflowModel | None:
        result = await self._session.execute(
            select(WorkflowModel).where(WorkflowModel.idempotency_key == idempotency_key)
        )
        return result.scalar_one_or_none()

    async def list_workflows(
        self,
        *,
        owner_id: UUID | None = None,
        status: str | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[WorkflowModel], int]:
        stmt = select(WorkflowModel)
        count_stmt = select(func.count()).select_from(WorkflowModel)
        if owner_id is not None:
            stmt = stmt.where(WorkflowModel.owner_id == owner_id)
            count_stmt = count_stmt.where(WorkflowModel.owner_id == owner_id)
        if status is not None:
            stmt = stmt.where(WorkflowModel.status == status)
            count_stmt = count_stmt.where(WorkflowModel.status == status)

        total = int((await self._session.execute(count_stmt)).scalar_one())
        rows = (
            await self._session.execute(
                stmt.order_by(WorkflowModel.created_at.desc()).offset(offset).limit(limit)
            )
        ).scalars()
        return list(rows), total

    async def acquire_execution_lock(
        self,
        *,
        workflow_id: UUID,
        worker_id: str,
        allowed_from_statuses: tuple[str, ...] = ("pending", "waiting_for_approval"),
    ) -> WorkflowModel:
        """Atomically transition a workflow to `running` if not already locked."""
        stmt = (
            update(WorkflowModel)
            .where(
                WorkflowModel.id == workflow_id,
                WorkflowModel.status.in_(allowed_from_statuses),
                (WorkflowModel.locked_by.is_(None) | (WorkflowModel.locked_by == worker_id)),
            )
            .values(status="running", locked_by=worker_id, updated_at=datetime.now(UTC))
        )
        res = await self._session.execute(stmt)
        if res.rowcount == 0:  # type: ignore[attr-defined]
            existing = await self.get_by_id(workflow_id)
            if existing is None:
                raise NotFoundError(f"Workflow {workflow_id} not found.")
            raise ConcurrencyConflictError(
                f"Workflow {workflow_id} is currently locked or in status '{existing.status}'."
            )
        await self._session.flush()
        wf = await self.get_by_id(workflow_id)
        assert wf is not None
        return wf

    async def release_execution_lock(
        self,
        *,
        workflow_id: UUID,
        worker_id: str,
    ) -> None:
        stmt = (
            update(WorkflowModel)
            .where(WorkflowModel.id == workflow_id, WorkflowModel.locked_by == worker_id)
            .values(locked_by=None, updated_at=datetime.now(UTC))
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def update_outcome(
        self,
        *,
        workflow_id: UUID,
        status: str,
        approval_status: str,
        execution_plan: dict[str, Any] | None = None,
        final_response: dict[str, Any] | None = None,
        error_details: dict[str, Any] | None = None,
        retry_count: int = 0,
        iteration_count: int = 0,
    ) -> WorkflowModel:
        wf = await self.get_by_id(workflow_id)
        if wf is None:
            raise NotFoundError(f"Workflow {workflow_id} not found.")
        wf.status = status
        wf.approval_status = approval_status
        if execution_plan is not None:
            wf.execution_plan = execution_plan
        if final_response is not None:
            wf.final_response = final_response
        wf.error_details = error_details
        wf.retry_count = retry_count
        wf.iteration_count = iteration_count
        wf.locked_by = None
        if status in {"completed", "failed", "cancelled"}:
            wf.completed_at = datetime.now(UTC)
        await self._session.flush()
        return wf


class TaskRepository:
    """Persistence for tasks and subtasks."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_task_with_subtasks(
        self,
        *,
        workflow_id: UUID,
        external_task_id: str,
        goal: str,
        intent: str,
        complexity: str,
        subtasks: list[dict[str, Any]],
    ) -> TaskModel:
        task = TaskModel(
            workflow_id=workflow_id,
            external_task_id=external_task_id,
            goal=goal,
            intent=intent,
            complexity=complexity,
            status="running",
        )
        self._session.add(task)
        await self._session.flush()

        for st in subtasks:
            self._session.add(
                SubtaskModel(
                    task_id=task.id,
                    workflow_id=workflow_id,
                    subtask_key=str(st["id"]),
                    description=str(st["description"]),
                    assigned_agent=str(st["assigned_agent"]),
                    dependencies=list(st.get("dependencies") or []),
                    priority=str(st.get("priority", "medium")),
                    status="pending",
                    requires_approval=bool(st.get("requires_approval", False)),
                )
            )
        await self._session.flush()
        return task


class ExecutionLogRepository:
    """Persistence for workflow events, agent executions, tool executions, and reviews."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def record_event(
        self,
        *,
        workflow_id: UUID,
        event_type: str,
        status: str,
        node_name: str | None = None,
        payload: dict[str, Any] | None = None,
        correlation_id: str | None = None,
    ) -> WorkflowEventModel:
        event = WorkflowEventModel(
            workflow_id=workflow_id,
            event_type=event_type,
            node_name=node_name,
            status=status,
            payload=payload or {},
            correlation_id=correlation_id,
        )
        self._session.add(event)
        await self._session.flush()
        return event

    async def list_events(self, workflow_id: UUID) -> list[WorkflowEventModel]:
        rows = (
            await self._session.execute(
                select(WorkflowEventModel)
                .where(WorkflowEventModel.workflow_id == workflow_id)
                .order_by(WorkflowEventModel.created_at.asc())
            )
        ).scalars()
        return list(rows)

    async def record_agent_execution(
        self,
        *,
        workflow_id: UUID,
        agent_name: str,
        status: str,
        subtask_id: str | None = None,
        input_payload: dict[str, Any] | None = None,
        output_payload: dict[str, Any] | None = None,
        error_details: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
    ) -> AgentExecutionModel:
        entry = AgentExecutionModel(
            workflow_id=workflow_id,
            subtask_id=subtask_id,
            agent_name=agent_name,
            status=status,
            input_payload=input_payload or {},
            output_payload=output_payload,
            error_details=error_details,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )
        self._session.add(entry)
        await self._session.flush()
        return entry

    async def record_tool_execution(
        self,
        *,
        workflow_id: UUID | None,
        agent_name: str,
        tool_name: str,
        status: str,
        input_args: dict[str, Any] | None = None,
        output_payload: dict[str, Any] | None = None,
        error_message: str | None = None,
        duration_ms: float = 0.0,
    ) -> ToolExecutionModel:
        entry = ToolExecutionModel(
            workflow_id=workflow_id,
            agent_name=agent_name,
            tool_name=tool_name,
            status=status,
            input_args=input_args or {},
            output_payload=output_payload,
            error_message=error_message,
            duration_ms=duration_ms,
        )
        self._session.add(entry)
        await self._session.flush()
        return entry

    async def record_review_result(
        self,
        *,
        workflow_id: UUID,
        iteration: int,
        approved: bool,
        score: float,
        issues: list[dict[str, Any]],
        feedback: str,
        requires_revision: bool,
        criteria_scores: dict[str, float] | None = None,
    ) -> ReviewResultModel:
        entry = ReviewResultModel(
            workflow_id=workflow_id,
            iteration=iteration,
            approved=approved,
            score=score,
            issues=issues,
            feedback=feedback,
            requires_revision=requires_revision,
            criteria_scores=criteria_scores or {},
        )
        self._session.add(entry)
        await self._session.flush()
        return entry


class ApprovalRepository:
    """Persistence and resolution for human-in-the-loop approval requests."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        workflow_id: UUID,
        requested_by_agent: str,
        reason: str,
        subtask_key: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> ApprovalRequestModel:
        req = ApprovalRequestModel(
            workflow_id=workflow_id,
            subtask_key=subtask_key,
            requested_by_agent=requested_by_agent,
            reason=reason,
            status="pending",
            payload=payload or {},
        )
        self._session.add(req)
        await self._session.flush()
        return req

    async def get_by_id(self, approval_id: UUID) -> ApprovalRequestModel | None:
        result = await self._session.execute(
            select(ApprovalRequestModel).where(ApprovalRequestModel.id == approval_id)
        )
        return result.scalar_one_or_none()

    async def resolve(
        self,
        *,
        approval_id: UUID,
        approved: bool,
        decision_by: UUID | None = None,
        decision_note: str | None = None,
    ) -> ApprovalRequestModel:
        req = await self.get_by_id(approval_id)
        if req is None:
            raise NotFoundError(f"Approval request {approval_id} not found.")
        if req.status != "pending":
            raise ConcurrencyConflictError(
                f"Approval request {approval_id} has already been resolved ({req.status})."
            )
        req.status = "approved" if approved else "rejected"
        req.decision_by = decision_by
        req.decision_note = decision_note
        req.decided_at = datetime.now(UTC)
        await self._session.flush()
        return req


class AgentRegistryRepository:
    """Persistence for registered agent metadata."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert(
        self,
        *,
        name: str,
        role: str,
        description: str,
        allowed_tools: list[str],
    ) -> AgentModel:
        existing = (
            await self._session.execute(select(AgentModel).where(AgentModel.name == name))
        ).scalar_one_or_none()
        if existing is None:
            existing = AgentModel(
                name=name,
                role=role,
                description=description,
                allowed_tools=allowed_tools,
            )
            self._session.add(existing)
        else:
            existing.role = role
            existing.description = description
            existing.allowed_tools = allowed_tools
        await self._session.flush()
        return existing

    async def list_all(self) -> list[AgentModel]:
        rows = (
            await self._session.execute(select(AgentModel).order_by(AgentModel.name.asc()))
        ).scalars()
        return list(rows)

    async def get_by_name(self, name: str) -> AgentModel | None:
        return (
            await self._session.execute(select(AgentModel).where(AgentModel.name == name))
        ).scalar_one_or_none()

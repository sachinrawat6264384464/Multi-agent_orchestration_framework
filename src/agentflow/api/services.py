"""Service layer coordinating workflow persistence, orchestration, and approvals."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from agentflow.api.schemas import (
    ApprovalResponse,
    WorkflowEventResponse,
    WorkflowListResponse,
    WorkflowResponse,
)
from agentflow.database.repositories import (
    ApprovalRepository,
    ExecutionLogRepository,
    TaskRepository,
    WorkflowRepository,
)
from agentflow.exceptions import AuthorizationError, NotFoundError, ValidationError
from agentflow.observability import new_correlation_id, redact_value
from agentflow.orchestration import ExecutionStatus
from agentflow.security import UserRole, ensure_workflow_access

if TYPE_CHECKING:
    from agentflow.database import DatabaseManager
    from agentflow.database.models import WorkflowModel
    from agentflow.orchestration import AgentFlow, WorkflowRunResult
    from agentflow.security import AuthenticatedPrincipal


def _sanitize_error_summary(error_details: dict[str, Any] | None) -> dict[str, Any] | None:
    if error_details is None:
        return None
    sanitized: dict[str, Any] = {
        "error_code": error_details.get("error_code", "AF_INTERNAL_ERROR"),
        "retryable": bool(error_details.get("retryable", False)),
    }
    if "message" in error_details:
        sanitized["message"] = redact_value(str(error_details["message"]))
    return sanitized


def _to_workflow_response(
    wf: WorkflowModel,
    *,
    pending_approval_id: UUID | None = None,
) -> WorkflowResponse:
    return WorkflowResponse(
        id=wf.id,
        owner_id=wf.owner_id,
        task_id=wf.task_id,
        user_input=wf.user_input,
        status=wf.status,
        approval_status=wf.approval_status,
        execution_plan=wf.execution_plan,
        final_response=wf.final_response,
        error_summary=_sanitize_error_summary(wf.error_details),
        retry_count=wf.retry_count,
        iteration_count=wf.iteration_count,
        correlation_id=wf.correlation_id,
        created_at=wf.created_at,
        updated_at=wf.updated_at,
        completed_at=wf.completed_at,
        pending_approval_id=pending_approval_id,
    )


class WorkflowService:
    """Encapsulates workflow lifecycle business logic with short DB transactions."""

    def __init__(self, *, db_manager: DatabaseManager, framework: AgentFlow) -> None:
        self._db = db_manager
        self._framework = framework

    async def create_and_run(
        self,
        *,
        principal: AuthenticatedPrincipal,
        user_input: str,
        task_id: str | None = None,
        context_data: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> WorkflowResponse:
        wf_id = uuid4()
        resolved_task_id = task_id or f"task_{str(wf_id)[:8]}"
        corr_id = new_correlation_id()

        async with self._db.session() as session:
            wf_repo = WorkflowRepository(session)
            log_repo = ExecutionLogRepository(session)
            if idempotency_key:
                existing = await wf_repo.get_by_idempotency_key(idempotency_key)
                if existing is not None:
                    ensure_workflow_access(principal, existing.owner_id)
                    return _to_workflow_response(existing)

            await wf_repo.create(
                workflow_id=wf_id,
                owner_id=principal.user_id,
                task_id=resolved_task_id,
                user_input=user_input,
                status=ExecutionStatus.PENDING.value,
                idempotency_key=idempotency_key,
                correlation_id=corr_id,
            )
            await log_repo.record_event(
                workflow_id=wf_id,
                event_type="workflow.created",
                status=ExecutionStatus.PENDING.value,
                correlation_id=corr_id,
            )

        # Execute graph outside DB transaction so connection pool is not held during LLM calls
        run_result = await self._framework.run(
            user_input,
            workflow_id=wf_id,
            task_id=resolved_task_id,
            context_data=context_data,
            correlation_id=corr_id,
        )
        return await self._persist_run_result(wf_id=wf_id, corr_id=corr_id, result=run_result)

    async def get_workflow(
        self, *, principal: AuthenticatedPrincipal, workflow_id: UUID
    ) -> WorkflowResponse:
        async with self._db.session() as session:
            wf = await WorkflowRepository(session).get_by_id(workflow_id)
            if wf is None:
                raise NotFoundError(f"Workflow {workflow_id} not found.")
            ensure_workflow_access(principal, wf.owner_id)
            return _to_workflow_response(wf)

    async def list_workflows(
        self,
        *,
        principal: AuthenticatedPrincipal,
        status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> WorkflowListResponse:
        owner_filter = None if principal.role == UserRole.ADMIN else principal.user_id
        offset = (page - 1) * page_size
        async with self._db.session() as session:
            rows, total = await WorkflowRepository(session).list_workflows(
                owner_id=owner_filter,
                status=status,
                offset=offset,
                limit=page_size,
            )
            return WorkflowListResponse(
                items=[_to_workflow_response(row) for row in rows],
                total=total,
                page=page,
                page_size=page_size,
            )

    async def resume_workflow(
        self,
        *,
        principal: AuthenticatedPrincipal,
        workflow_id: UUID,
        resume_payload: dict[str, Any],
    ) -> WorkflowResponse:
        async with self._db.session() as session:
            wf = await WorkflowRepository(session).get_by_id(workflow_id)
            if wf is None:
                raise NotFoundError(f"Workflow {workflow_id} not found.")
            ensure_workflow_access(principal, wf.owner_id)
            if wf.status != ExecutionStatus.WAITING_FOR_APPROVAL.value:
                raise ValidationError(
                    f"Workflow {workflow_id} is in status '{wf.status}' and cannot be resumed."
                )
            corr_id = wf.correlation_id

        run_result = await self._framework.resume(workflow_id, resume_payload=resume_payload)
        return await self._persist_run_result(
            wf_id=workflow_id,
            corr_id=corr_id,
            result=run_result,
        )

    async def cancel_workflow(
        self, *, principal: AuthenticatedPrincipal, workflow_id: UUID
    ) -> WorkflowResponse:
        async with self._db.session() as session:
            wf_repo = WorkflowRepository(session)
            log_repo = ExecutionLogRepository(session)
            wf = await wf_repo.get_by_id(workflow_id)
            if wf is None:
                raise NotFoundError(f"Workflow {workflow_id} not found.")
            ensure_workflow_access(principal, wf.owner_id)
            if wf.status in {
                ExecutionStatus.COMPLETED.value,
                ExecutionStatus.CANCELLED.value,
                ExecutionStatus.FAILED.value,
            }:
                raise ValidationError(
                    f"Workflow {workflow_id} is already in terminal status '{wf.status}'."
                )

            updated = await wf_repo.update_outcome(
                workflow_id=workflow_id,
                status=ExecutionStatus.CANCELLED.value,
                approval_status=wf.approval_status,
                error_details={
                    "error_code": "AF_WORKFLOW_CANCELLED",
                    "message": "Cancelled by user",
                },
                retry_count=wf.retry_count,
                iteration_count=wf.iteration_count,
            )
            await log_repo.record_event(
                workflow_id=workflow_id,
                event_type="workflow.cancelled",
                status=ExecutionStatus.CANCELLED.value,
                correlation_id=wf.correlation_id,
            )
            return _to_workflow_response(updated)

    async def get_events(
        self, *, principal: AuthenticatedPrincipal, workflow_id: UUID
    ) -> list[WorkflowEventResponse]:
        async with self._db.session() as session:
            wf = await WorkflowRepository(session).get_by_id(workflow_id)
            if wf is None:
                raise NotFoundError(f"Workflow {workflow_id} not found.")
            ensure_workflow_access(principal, wf.owner_id)
            events = await ExecutionLogRepository(session).list_events(workflow_id)
            return [
                WorkflowEventResponse(
                    id=ev.id,
                    workflow_id=ev.workflow_id,
                    event_type=ev.event_type,
                    node_name=ev.node_name,
                    status=ev.status,
                    payload=ev.payload,
                    correlation_id=ev.correlation_id,
                    created_at=ev.created_at,
                )
                for ev in events
            ]

    async def resolve_approval(
        self,
        *,
        principal: AuthenticatedPrincipal,
        approval_id: UUID,
        approved: bool,
        note: str | None = None,
    ) -> ApprovalResponse:
        async with self._db.session() as session:
            approval_repo = ApprovalRepository(session)
            wf_repo = WorkflowRepository(session)

            req = await approval_repo.get_by_id(approval_id)
            if req is None:
                raise NotFoundError(f"Approval request {approval_id} not found.")

            wf = await wf_repo.get_by_id(req.workflow_id)
            if wf is None:
                raise NotFoundError(f"Workflow {req.workflow_id} not found.")

            if (
                principal.role not in {UserRole.ADMIN, UserRole.OPERATOR}
                and wf.owner_id != principal.user_id
            ):
                raise AuthorizationError("You are not authorized to decide this approval.")

            resolved = await approval_repo.resolve(
                approval_id=approval_id,
                approved=approved,
                decision_by=principal.user_id,
                decision_note=note,
            )
            wf_id = wf.id
            corr_id = wf.correlation_id
            decided_at = resolved.decided_at
            resolved_id = resolved.id
            resolved_status = resolved.status

        resume_payload: dict[str, Any] = {"approved": approved}
        if note:
            resume_payload["reason"] = note

        run_result = await self._framework.resume(wf_id, resume_payload=resume_payload)
        updated_wf = await self._persist_run_result(
            wf_id=wf_id,
            corr_id=corr_id,
            result=run_result,
        )
        return ApprovalResponse(
            approval_id=resolved_id,
            workflow_id=wf_id,
            status=resolved_status,
            workflow_status=updated_wf.status,
            decided_at=decided_at,
        )

    async def _persist_run_result(
        self,
        *,
        wf_id: UUID,
        corr_id: str | None,
        result: WorkflowRunResult,
    ) -> WorkflowResponse:
        state_snapshot = await self._framework.get_state(wf_id) or {}
        plan = state_snapshot.get("execution_plan")

        async with self._db.session() as session:
            wf_repo = WorkflowRepository(session)
            task_repo = TaskRepository(session)
            log_repo = ExecutionLogRepository(session)
            approval_repo = ApprovalRepository(session)

            if isinstance(plan, dict) and plan.get("subtasks"):
                await task_repo.create_task_with_subtasks(
                    workflow_id=wf_id,
                    external_task_id=result.task_id,
                    goal=str(plan.get("goal", "")),
                    intent=str(plan.get("intent", "general_task")),
                    complexity=str(plan.get("complexity", "medium")),
                    subtasks=list(plan.get("subtasks", [])),
                )

            for idx, rev in enumerate(result.review_results, start=1):
                await log_repo.record_review_result(
                    workflow_id=wf_id,
                    iteration=idx,
                    approved=bool(rev.get("approved")),
                    score=float(rev.get("score", 0.0)),
                    issues=list(rev.get("issues", [])),
                    feedback=str(rev.get("feedback", "")),
                    requires_revision=bool(rev.get("requires_revision", False)),
                    criteria_scores=dict(rev.get("criteria_scores", {})),
                )

            pending_approval_id: UUID | None = None
            if result.status == ExecutionStatus.WAITING_FOR_APPROVAL:
                approval_req = state_snapshot.get("approval_request") or {}
                created_req = await approval_repo.create(
                    workflow_id=wf_id,
                    requested_by_agent=str(approval_req.get("agent", "orchestrator")),
                    reason=str(approval_req.get("reason", "Human approval required.")),
                    subtask_key=approval_req.get("subtask_id"),
                    payload=approval_req if isinstance(approval_req, dict) else {},
                )
                pending_approval_id = created_req.id

            wf = await wf_repo.update_outcome(
                workflow_id=wf_id,
                status=result.status.value,
                approval_status=result.approval_status.value,
                execution_plan=plan if isinstance(plan, dict) else None,
                final_response=result.final_response,
                error_details=result.error_details,
                retry_count=result.retry_count,
                iteration_count=result.iteration_count,
            )
            await log_repo.record_event(
                workflow_id=wf_id,
                event_type=f"workflow.{result.status.value}",
                status=result.status.value,
                correlation_id=corr_id,
            )
            return _to_workflow_response(wf, pending_approval_id=pending_approval_id)

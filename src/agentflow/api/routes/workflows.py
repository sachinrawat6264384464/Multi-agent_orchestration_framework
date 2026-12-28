"""Workflow orchestration endpoints (`/api/v1/workflows`)."""

from uuid import UUID

from fastapi import APIRouter, Depends, Query, status

from agentflow.api.dependencies import (
    AppContainer,
    get_container,
    get_current_principal,
)
from agentflow.api.schemas import (
    WorkflowCreateRequest,
    WorkflowEventResponse,
    WorkflowListResponse,
    WorkflowResponse,
    WorkflowResumeRequest,
)
from agentflow.api.services import WorkflowService
from agentflow.security import AuthenticatedPrincipal

router = APIRouter(prefix="/workflows", tags=["workflows"])


@router.post("", response_model=WorkflowResponse, status_code=status.HTTP_201_CREATED)
async def create_workflow(
    payload: WorkflowCreateRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> WorkflowResponse:
    """Create and execute a multi-agent workflow."""
    service = WorkflowService(db_manager=container.db, framework=container.framework)
    return await service.create_and_run(
        principal=principal,
        user_input=payload.user_input,
        task_id=payload.task_id,
        context_data=payload.context_data,
        idempotency_key=payload.idempotency_key,
    )


@router.get("", response_model=WorkflowListResponse)
async def list_workflows(
    status_filter: str | None = Query(default=None, alias="status"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> WorkflowListResponse:
    """List workflows with pagination and optional status filtering."""
    service = WorkflowService(db_manager=container.db, framework=container.framework)
    return await service.list_workflows(
        principal=principal,
        status=status_filter,
        page=page,
        page_size=page_size,
    )


@router.get("/{workflow_id}", response_model=WorkflowResponse)
async def get_workflow(
    workflow_id: UUID,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> WorkflowResponse:
    """Get details and status of a specific workflow."""
    service = WorkflowService(db_manager=container.db, framework=container.framework)
    return await service.get_workflow(principal=principal, workflow_id=workflow_id)


@router.post("/{workflow_id}/resume", response_model=WorkflowResponse)
async def resume_workflow(
    workflow_id: UUID,
    payload: WorkflowResumeRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> WorkflowResponse:
    """Resume an interrupted workflow."""
    service = WorkflowService(db_manager=container.db, framework=container.framework)
    return await service.resume_workflow(
        principal=principal,
        workflow_id=workflow_id,
        resume_payload=payload.resume_payload,
    )


@router.post("/{workflow_id}/cancel", response_model=WorkflowResponse)
async def cancel_workflow(
    workflow_id: UUID,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> WorkflowResponse:
    """Cancel an active or pending workflow safely."""
    service = WorkflowService(db_manager=container.db, framework=container.framework)
    return await service.cancel_workflow(principal=principal, workflow_id=workflow_id)


@router.get("/{workflow_id}/events", response_model=list[WorkflowEventResponse])
async def get_workflow_events(
    workflow_id: UUID,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> list[WorkflowEventResponse]:
    """Retrieve ordered lifecycle events for a workflow."""
    service = WorkflowService(db_manager=container.db, framework=container.framework)
    return await service.get_events(principal=principal, workflow_id=workflow_id)

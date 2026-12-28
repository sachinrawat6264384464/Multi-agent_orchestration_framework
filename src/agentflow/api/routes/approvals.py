"""Human-in-the-loop approval endpoints (`/api/v1/approvals`)."""

from uuid import UUID

from fastapi import APIRouter, Depends

from agentflow.api.dependencies import (
    AppContainer,
    get_container,
    get_current_principal,
)
from agentflow.api.schemas import ApprovalDecisionRequest, ApprovalResponse
from agentflow.api.services import WorkflowService
from agentflow.security import AuthenticatedPrincipal

router = APIRouter(prefix="/approvals", tags=["approvals"])


@router.post("/{approval_id}", response_model=ApprovalResponse)
async def submit_approval_decision(
    approval_id: UUID,
    payload: ApprovalDecisionRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> ApprovalResponse:
    """Submit an approval or rejection for a paused workflow approval request."""
    service = WorkflowService(db_manager=container.db, framework=container.framework)
    return await service.resolve_approval(
        principal=principal,
        approval_id=approval_id,
        approved=payload.approved,
        note=payload.note,
    )

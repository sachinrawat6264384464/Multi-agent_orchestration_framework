"""Agent discovery endpoints (`/api/v1/agents`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends

from agentflow.api.dependencies import AppContainer, get_container, get_current_principal
from agentflow.api.schemas import AgentResponse
from agentflow.exceptions import NotFoundError

if TYPE_CHECKING:
    from agentflow.security import AuthenticatedPrincipal

router = APIRouter(prefix="/agents", tags=["agents"])


@router.get("", response_model=list[AgentResponse])
async def list_agents(
    _principal: AuthenticatedPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> list[AgentResponse]:
    """List all registered specialized and custom agents."""
    return [AgentResponse.model_validate(item) for item in container.framework.list_agents()]


@router.get("/{agent_id}", response_model=AgentResponse)
async def get_agent(
    agent_id: str,
    _principal: AuthenticatedPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> AgentResponse:
    """Get metadata for a specific agent by ID/name."""
    for item in container.framework.list_agents():
        if item["name"] == agent_id:
            return AgentResponse.model_validate(item)
    raise NotFoundError(f"Agent '{agent_id}' not found.")

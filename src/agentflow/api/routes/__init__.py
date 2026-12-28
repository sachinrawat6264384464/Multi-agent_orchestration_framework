"""API v1 router registry."""

from fastapi import APIRouter

from agentflow.api.routes.agents import router as agents_router
from agentflow.api.routes.approvals import router as approvals_router
from agentflow.api.routes.auth import router as auth_router
from agentflow.api.routes.health import router as health_router
from agentflow.api.routes.workflows import router as workflows_router

v1_router = APIRouter()
v1_router.include_router(health_router)
v1_router.include_router(auth_router)
v1_router.include_router(workflows_router)
v1_router.include_router(agents_router)
v1_router.include_router(approvals_router)

__all__ = ["v1_router"]

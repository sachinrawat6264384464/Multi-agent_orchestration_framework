"""Health and readiness probe endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from agentflow import __version__
from agentflow.api.dependencies import AppContainer, get_container
from agentflow.api.schemas import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    container: AppContainer = Depends(get_container),
) -> HealthResponse:
    """Liveness check endpoint."""
    return HealthResponse(
        status="ok",
        app=container.settings.app_name,
        version=__version__,
    )


@router.get("/ready", response_model=ReadinessResponse)
async def readiness_check(
    response: Response,
    container: AppContainer = Depends(get_container),
) -> ReadinessResponse:
    """Readiness check verifying PostgreSQL connectivity."""
    db_ok = await container.db.ping()
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(status="degraded", database="unavailable")
    return ReadinessResponse(status="ready", database="ok")

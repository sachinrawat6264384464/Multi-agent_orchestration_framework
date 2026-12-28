"""FastAPI application factory, lifespan management, and exception handlers."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agentflow import __version__
from agentflow.api.dependencies import AppContainer
from agentflow.api.middleware import (
    CorrelationIDMiddleware,
    RateLimitMiddleware,
    RequestSizeLimitMiddleware,
)
from agentflow.api.routes import v1_router
from agentflow.config import AgentFlowSettings, get_settings
from agentflow.database import AgentRegistryRepository, DatabaseCheckpointer, DatabaseManager
from agentflow.exceptions import AgentFlowError, ErrorCode
from agentflow.observability import configure_logging, get_logger
from agentflow.orchestration import AgentFlow
from agentflow.security import PasswordManager, TokenService

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_logger = get_logger(__name__)


def create_app(
    *,
    settings: AgentFlowSettings | None = None,
    db_manager: DatabaseManager | None = None,
    framework: AgentFlow | None = None,
) -> FastAPI:
    """Create and configure the AgentFlow FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(
        level=resolved_settings.log_level,
        log_format=resolved_settings.log_format,
    )

    owns_db = db_manager is None
    resolved_db = db_manager or DatabaseManager.from_settings(resolved_settings)
    resolved_framework = framework or AgentFlow(
        settings=resolved_settings,
        checkpointer=DatabaseCheckpointer(resolved_db),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = AppContainer(
            settings=resolved_settings,
            db=resolved_db,
            framework=resolved_framework,
            password_manager=PasswordManager(),
            token_service=TokenService(resolved_settings),
        )
        # Sync registered agents into database catalog when schema exists
        try:
            async with resolved_db.session() as session:
                repo = AgentRegistryRepository(session)
                for agent_info in resolved_framework.list_agents():
                    await repo.upsert(
                        name=str(agent_info["name"]),
                        role=str(agent_info["role"]),
                        description=str(agent_info["description"]),
                        allowed_tools=list(agent_info.get("allowed_tools", [])),
                    )
        except Exception as exc:
            _logger.warning("agent_catalog_sync_skipped", reason=str(exc))

        try:
            yield
        finally:
            if owns_db:
                await resolved_db.close()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Correlation-ID"],
    )
    app.add_middleware(CorrelationIDMiddleware)
    app.add_middleware(
        RequestSizeLimitMiddleware,
        max_bytes=resolved_settings.max_request_body_bytes,
    )
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_minute=resolved_settings.rate_limit_per_minute,
    )

    _register_exception_handlers(app)
    app.include_router(v1_router, prefix=resolved_settings.api_prefix)
    return app


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AgentFlowError)
    async def handle_agentflow_error(
        _request: Request, exc: AgentFlowError
    ) -> JSONResponse:
        _logger.warning(
            "api_domain_error",
            error_code=str(exc.code),
            http_status=exc.http_status,
            message=exc.message,
        )
        return JSONResponse(
            status_code=exc.http_status,
            content=exc.to_dict(include_internal=False),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error_code": ErrorCode.VALIDATION_ERROR.value,
                "message": "Request validation failed.",
                "retryable": False,
                "errors": [
                    {
                        "loc": list(err.get("loc", ())),
                        "msg": err.get("msg", "Invalid value"),
                    }
                    for err in exc.errors()
                ],
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        _logger.error("api_unhandled_exception", error=str(exc), exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": ErrorCode.INTERNAL_ERROR.value,
                "message": "An unexpected internal error occurred.",
                "retryable": False,
            },
        )

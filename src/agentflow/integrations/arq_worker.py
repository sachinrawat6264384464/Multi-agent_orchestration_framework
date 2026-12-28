"""Optional Redis/ARQ background worker integration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from agentflow.config import get_settings
from agentflow.database import DatabaseCheckpointer, DatabaseManager
from agentflow.observability import get_logger
from agentflow.orchestration.engine import AgentFlow

if TYPE_CHECKING:
    from arq.connections import RedisSettings

_logger = get_logger(__name__)


def build_arq_redis_settings(redis_url: str | None = None) -> RedisSettings:
    """Parse a Redis URL into ARQ `RedisSettings`."""
    from arq.connections import RedisSettings

    secret_url = get_settings().redis_url
    resolved = (
        redis_url
        or (secret_url.get_secret_value() if secret_url is not None else "redis://localhost:6379/0")
    )
    return RedisSettings.from_dsn(resolved)


async def run_workflow_job(
    ctx: dict[str, Any],
    *,
    workflow_id: str,
    user_input: str,
    context_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """ARQ background job executing an AgentFlow workflow."""
    framework: AgentFlow | None = ctx.get("framework")
    if framework is None:
        settings = get_settings()
        db = DatabaseManager.from_settings(settings)
        framework = AgentFlow(settings=settings, checkpointer=DatabaseCheckpointer(db))
        ctx["framework"] = framework
        ctx["db"] = db

    _logger.info("arq_workflow_job_started", workflow_id=workflow_id)
    result = await framework.run(
        user_input,
        workflow_id=workflow_id,
        context_data=context_data,
    )
    return result.model_dump()


async def _startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    db = DatabaseManager.from_settings(settings)
    ctx["db"] = db
    ctx["framework"] = AgentFlow(
        settings=settings,
        checkpointer=DatabaseCheckpointer(db),
    )


async def _shutdown(ctx: dict[str, Any]) -> None:
    db: DatabaseManager | None = ctx.get("db")
    if db is not None:
        await db.close()


class ArqWorkerSettings:
    """ARQ worker configuration (requires `agentflow[redis]` and a Redis server)."""

    functions: ClassVar[list[Any]] = [run_workflow_job]
    on_startup = _startup
    on_shutdown = _shutdown
    max_jobs = 10
    job_timeout = 600

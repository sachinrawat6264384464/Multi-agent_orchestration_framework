"""Async SQLAlchemy 2.0 database engine, session pooling, and transaction management."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from agentflow.exceptions import PersistenceError
from agentflow.observability import get_logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from agentflow.config import AgentFlowSettings

_logger = get_logger(__name__)


class DatabaseManager:
    """Manages async SQLAlchemy engine pooling and transactional sessions."""

    def __init__(
        self,
        database_url: str,
        *,
        pool_size: int = 10,
        max_overflow: int = 20,
        pool_timeout: float = 30.0,
        echo: bool = False,
    ) -> None:
        self._database_url = database_url
        engine_kwargs: dict[str, Any] = {
            "echo": echo,
            "future": True,
        }
        if database_url.startswith("sqlite"):
            engine_kwargs["connect_args"] = {"timeout": 30.0}
        else:
            engine_kwargs.update(
                {
                    "pool_size": pool_size,
                    "max_overflow": max_overflow,
                    "pool_timeout": pool_timeout,
                    "pool_pre_ping": True,
                }
            )
        self._engine: AsyncEngine = create_async_engine(database_url, **engine_kwargs)
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    @classmethod
    def from_settings(cls, settings: AgentFlowSettings) -> DatabaseManager:
        """Construct a `DatabaseManager` from `AgentFlowSettings`."""
        return cls(
            settings.database_url.get_secret_value(),
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_timeout=settings.db_pool_timeout,
            echo=settings.db_echo_sql,
        )

    @property
    def engine(self) -> AsyncEngine:
        """Return the underlying SQLAlchemy `AsyncEngine`."""
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        """Return the configured `async_sessionmaker`."""
        return self._session_factory

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a transactional `AsyncSession` with automatic commit/rollback."""
        async with self._session_factory() as db_session:
            try:
                yield db_session
                await db_session.commit()
            except SQLAlchemyError as exc:
                await db_session.rollback()
                _logger.error("database_transaction_failed", error=str(exc))
                raise PersistenceError(
                    f"Database transaction failed: {exc}",
                    cause=exc,
                ) from exc
            except Exception:
                await db_session.rollback()
                raise

    async def ping(self) -> bool:
        """Verify database connectivity with a lightweight query."""
        try:
            async with self._engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            _logger.warning("database_ping_failed", error=str(exc))
            return False

    async def create_schema(self) -> None:
        """Create all ORM tables (intended for test environments)."""
        from agentflow.database.models import Base

        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        """Dispose all pooled database connections cleanly."""
        await self._engine.dispose()

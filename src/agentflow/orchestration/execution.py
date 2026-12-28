"""Reliable execution engine with timeouts, exponential backoff, locks, and cancellation."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from agentflow.exceptions import (
    ConcurrencyConflictError,
    WorkflowCancelledError,
    WorkflowTimeoutError,
    is_retryable_exception,
)
from agentflow.observability import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

T = TypeVar("T")

_logger = get_logger(__name__)


class TaskLock(Protocol):
    """Coordination lock preventing two workers from executing the same task concurrently."""

    async def acquire(self, key: str, *, ttl_seconds: float = 300.0) -> bool:
        """Attempt to acquire an exclusive lock for `key`."""

    async def release(self, key: str) -> None:
        """Release a previously acquired lock for `key`."""


class InMemoryTaskLock:
    """Process-local async lock store used when Redis is not configured."""

    def __init__(self) -> None:
        self._held: set[str] = set()
        self._guard = asyncio.Lock()

    async def acquire(self, key: str, *, ttl_seconds: float = 300.0) -> bool:
        del ttl_seconds
        async with self._guard:
            if key in self._held:
                return False
            self._held.add(key)
            return True

    async def release(self, key: str) -> None:
        async with self._guard:
            self._held.discard(key)


class RedisTaskLock:
    """Optional Redis-backed distributed lock using `SET NX PX` and Lua release."""

    _RELEASE_LUA = (
        "if redis.call('get', KEYS[1]) == ARGV[1] then "
        "return redis.call('del', KEYS[1]) else return 0 end"
    )

    def __init__(self, redis_url: str, *, owner_token: str) -> None:
        import redis.asyncio as aioredis

        self._client = aioredis.Redis.from_url(redis_url, decode_responses=True)
        self._owner_token = owner_token

    async def acquire(self, key: str, *, ttl_seconds: float = 300.0) -> bool:
        ttl_ms = max(1000, int(ttl_seconds * 1000))
        acquired = await self._client.set(
            f"agentflow:lock:{key}",
            self._owner_token,
            nx=True,
            px=ttl_ms,
        )
        return bool(acquired)

    async def release(self, key: str) -> None:
        await self._client.eval(
            self._RELEASE_LUA,
            1,
            f"agentflow:lock:{key}",
            self._owner_token,
        )

    async def close(self) -> None:
        await self._client.aclose()


class ExecutionEngine:
    """Coordinates sync/async execution, retries, timeouts, idempotency, and cancellation."""

    def __init__(
        self,
        *,
        lock: TaskLock | None = None,
        task_timeout_seconds: float = 300.0,
        max_retries: int = 3,
        retry_base_delay_seconds: float = 0.5,
        retry_max_delay_seconds: float = 10.0,
    ) -> None:
        self._lock: TaskLock = lock or InMemoryTaskLock()
        self._task_timeout_seconds = task_timeout_seconds
        self._max_retries = max_retries
        self._base_delay = retry_base_delay_seconds
        self._max_delay = retry_max_delay_seconds
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._statuses: dict[str, str] = {}
        self._idempotency_results: dict[str, Any] = {}

    def get_status(self, execution_key: str) -> str | None:
        """Return tracked execution status for `execution_key`."""
        return self._statuses.get(execution_key)

    async def cancel(self, execution_key: str) -> bool:
        """Request graceful cancellation of an active async execution."""
        task = self._active_tasks.get(execution_key)
        if task is None or task.done():
            return False
        self._statuses[execution_key] = "cancelled"
        task.cancel()
        return True

    async def execute_async(
        self,
        execution_key: str,
        fn: Callable[[], Awaitable[T]],
        *,
        idempotency_key: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
    ) -> T:
        """Execute an async workload with lock coordination, timeout, and backoff retries."""
        if idempotency_key and idempotency_key in self._idempotency_results:
            cached: T = self._idempotency_results[idempotency_key]
            return cached

        resolved_timeout = (
            timeout_seconds if timeout_seconds is not None else self._task_timeout_seconds
        )
        acquired = await self._lock.acquire(execution_key, ttl_seconds=resolved_timeout)
        if not acquired:
            raise ConcurrencyConflictError(
                f"Task '{execution_key}' is already executing on another worker."
            )

        self._statuses[execution_key] = "running"
        attempts = max(1, (self._max_retries if max_retries is None else max_retries) + 1)

        async def _run_with_retries() -> T:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(attempts),
                wait=wait_exponential(
                    multiplier=self._base_delay,
                    min=self._base_delay,
                    max=self._max_delay,
                ),
                retry=retry_if_exception(is_retryable_exception),
                reraise=True,
            ):
                with attempt:
                    return await fn()
            raise RuntimeError("Unreachable retry termination")

        task = asyncio.create_task(_run_with_retries())
        self._active_tasks[execution_key] = task
        try:
            result = await asyncio.wait_for(task, timeout=resolved_timeout)
            self._statuses[execution_key] = "completed"
            if idempotency_key:
                self._idempotency_results[idempotency_key] = result
            return result
        except asyncio.CancelledError as exc:
            self._statuses[execution_key] = "cancelled"
            _logger.info("execution_cancelled", execution_key=execution_key)
            raise WorkflowCancelledError(
                f"Execution '{execution_key}' was cancelled.",
                cause=exc,
            ) from exc
        except TimeoutError as exc:
            task.cancel()
            self._statuses[execution_key] = "failed"
            _logger.warning("execution_timed_out", execution_key=execution_key)
            raise WorkflowTimeoutError(
                f"Execution '{execution_key}' exceeded timeout of {resolved_timeout}s.",
                cause=exc,
            ) from exc
        except Exception:
            self._statuses[execution_key] = "failed"
            raise
        finally:
            self._active_tasks.pop(execution_key, None)
            await self._lock.release(execution_key)

    def execute_sync(
        self,
        execution_key: str,
        fn: Callable[[], Coroutine[Any, Any, T]],
        *,
        idempotency_key: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
    ) -> T:
        """Run `execute_async` synchronously when outside an active event loop."""
        return asyncio.run(
            self.execute_async(
                execution_key,
                fn,
                idempotency_key=idempotency_key,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
        )

"""Long-term persistent knowledge and user-approved preference memory."""

from __future__ import annotations

from typing import Any

from agentflow.memory.base import MemoryRecord, MemoryScope, MemoryStore


class LongTermMemory:
    """Stores completed task summaries, reusable knowledge, and approved preferences."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def remember(
        self,
        namespace: str,
        key: str,
        value: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        record = MemoryRecord(
            scope=MemoryScope.LONG_TERM,
            namespace=namespace,
            key=key,
            value=value,
            workflow_id=None,
            metadata=metadata or {},
        )
        return await self._store.save(record)

    async def recall(self, namespace: str, key: str) -> dict[str, Any] | None:
        rec = await self._store.get(
            scope=MemoryScope.LONG_TERM,
            namespace=namespace,
            key=key,
            workflow_id=None,
        )
        return rec.value if rec is not None else None

    async def search_namespace(self, namespace: str, *, limit: int = 50) -> list[MemoryRecord]:
        return await self._store.query(
            scope=MemoryScope.LONG_TERM,
            namespace=namespace,
            limit=limit,
        )

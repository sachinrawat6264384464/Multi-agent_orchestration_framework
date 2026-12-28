"""Short-term workflow-scoped memory layer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agentflow.memory.base import MemoryRecord, MemoryScope, MemoryStore

if TYPE_CHECKING:
    from uuid import UUID


class ShortTermMemory:
    """Stores transient context, messages, and intermediate results for a workflow."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def set(
        self,
        workflow_id: UUID,
        key: str,
        value: dict[str, Any],
        *,
        namespace: str = "workflow_context",
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        record = MemoryRecord(
            scope=MemoryScope.SHORT_TERM,
            namespace=namespace,
            key=key,
            value=value,
            workflow_id=workflow_id,
            metadata=metadata or {},
        )
        return await self._store.save(record)

    async def get(
        self,
        workflow_id: UUID,
        key: str,
        *,
        namespace: str = "workflow_context",
    ) -> dict[str, Any] | None:
        rec = await self._store.get(
            scope=MemoryScope.SHORT_TERM,
            namespace=namespace,
            key=key,
            workflow_id=workflow_id,
        )
        return rec.value if rec is not None else None

    async def list_workflow_entries(
        self, workflow_id: UUID, *, limit: int = 100
    ) -> list[MemoryRecord]:
        return await self._store.query(
            scope=MemoryScope.SHORT_TERM,
            workflow_id=workflow_id,
            limit=limit,
        )

    async def clear_workflow(self, workflow_id: UUID) -> int:
        return await self._store.clear_scope(
            scope=MemoryScope.SHORT_TERM,
            workflow_id=workflow_id,
        )

"""Agent-specific namespaced memory and approved shared memory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agentflow.exceptions import ValidationError
from agentflow.memory.base import MemoryRecord, MemoryScope, MemoryStore

if TYPE_CHECKING:
    from uuid import UUID

DEFAULT_AGENT_NAMESPACES: dict[str, str] = {
    "planner": "planner_memory",
    "researcher": "researcher_memory",
    "developer": "developer_memory",
    "reviewer": "reviewer_memory",
}


class AgentMemory:
    """Isolated memory namespace dedicated to a specific specialized agent."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    @staticmethod
    def namespace_for(agent_name: str) -> str:
        return DEFAULT_AGENT_NAMESPACES.get(agent_name, f"{agent_name}_memory")

    async def set(
        self,
        agent_name: str,
        key: str,
        value: dict[str, Any],
        *,
        workflow_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        record = MemoryRecord(
            scope=MemoryScope.AGENT,
            namespace=self.namespace_for(agent_name),
            key=key,
            value=value,
            workflow_id=workflow_id,
            metadata=metadata or {},
        )
        return await self._store.save(record)

    async def get(
        self,
        agent_name: str,
        key: str,
        *,
        workflow_id: UUID | None = None,
    ) -> dict[str, Any] | None:
        rec = await self._store.get(
            scope=MemoryScope.AGENT,
            namespace=self.namespace_for(agent_name),
            key=key,
            workflow_id=workflow_id,
        )
        return rec.value if rec is not None else None

    async def get_all(
        self,
        agent_name: str,
        *,
        workflow_id: UUID | None = None,
        limit: int = 50,
    ) -> dict[str, dict[str, Any]]:
        records = await self._store.query(
            scope=MemoryScope.AGENT,
            namespace=self.namespace_for(agent_name),
            workflow_id=workflow_id,
            limit=limit,
        )
        return {rec.key: rec.value for rec in records}


class SharedMemory:
    """Cross-agent shared memory storing explicitly approved knowledge entries."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def publish(
        self,
        key: str,
        value: dict[str, Any],
        *,
        approved: bool = True,
        workflow_id: UUID | None = None,
        publisher: str = "system",
    ) -> MemoryRecord:
        if not approved:
            raise ValidationError("Only approved entries may be written to shared memory.")
        record = MemoryRecord(
            scope=MemoryScope.SHARED,
            namespace="shared_memory",
            key=key,
            value=value,
            workflow_id=workflow_id,
            metadata={"approved": True, "publisher": publisher},
        )
        return await self._store.save(record)

    async def get(
        self,
        key: str,
        *,
        workflow_id: UUID | None = None,
    ) -> dict[str, Any] | None:
        rec = await self._store.get(
            scope=MemoryScope.SHARED,
            namespace="shared_memory",
            key=key,
            workflow_id=workflow_id,
        )
        return rec.value if rec is not None else None

    async def read_all(
        self,
        *,
        workflow_id: UUID | None = None,
        limit: int = 50,
    ) -> dict[str, dict[str, Any]]:
        records = await self._store.query(
            scope=MemoryScope.SHARED,
            namespace="shared_memory",
            workflow_id=workflow_id,
            limit=limit,
        )
        return {rec.key: rec.value for rec in records}

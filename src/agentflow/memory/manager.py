"""Unified MemoryManager coordinating short-term, long-term, agent, and shared memory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agentflow.memory.agent_memory import AgentMemory, SharedMemory
from agentflow.memory.long_term import LongTermMemory
from agentflow.memory.short_term import ShortTermMemory
from agentflow.memory.stores import InMemoryStore, PostgresMemoryStore

if TYPE_CHECKING:
    from uuid import UUID

    from agentflow.database.connection import DatabaseManager
    from agentflow.memory.base import MemoryStore


class MemoryManager:
    """High-level coordinator decoupled from individual agent implementations."""

    def __init__(self, store: MemoryStore | None = None) -> None:
        self.store: MemoryStore = store or InMemoryStore()
        self.short_term = ShortTermMemory(self.store)
        self.long_term = LongTermMemory(self.store)
        self.agent = AgentMemory(self.store)
        self.shared = SharedMemory(self.store)

    @classmethod
    def with_postgres(cls, db_manager: DatabaseManager) -> MemoryManager:
        """Construct a PostgreSQL-backed `MemoryManager`."""
        return cls(store=PostgresMemoryStore(db_manager))

    async def build_agent_memory_snapshot(
        self,
        *,
        agent_name: str,
        workflow_id: UUID,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Fetch isolated agent memory and shared memory for execution context."""
        agent_entries = await self.agent.get_all(agent_name, workflow_id=workflow_id)
        shared_entries = await self.shared.read_all(workflow_id=workflow_id)
        return agent_entries, shared_entries

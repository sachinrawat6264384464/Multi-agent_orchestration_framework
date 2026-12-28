"""Abstract memory interfaces and schemas for AgentFlow."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class MemoryScope(StrEnum):
    """Supported memory isolation layers."""

    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"
    AGENT = "agent"
    SHARED = "shared"


class MemoryRecord(BaseModel):
    """Validated memory entry stored across AgentFlow memory layers."""

    id: UUID = Field(default_factory=uuid4)
    scope: MemoryScope
    namespace: str
    key: str
    value: dict[str, Any]
    workflow_id: UUID | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryStore(ABC):
    """Abstract storage backend for short-term, long-term, agent, and shared memory."""

    @abstractmethod
    async def save(self, record: MemoryRecord) -> MemoryRecord:
        """Persist or upsert a memory record."""

    @abstractmethod
    async def get(
        self,
        *,
        scope: MemoryScope,
        namespace: str,
        key: str,
        workflow_id: UUID | None = None,
    ) -> MemoryRecord | None:
        """Fetch a single memory record by scope, namespace, and key."""

    @abstractmethod
    async def query(
        self,
        *,
        scope: MemoryScope,
        namespace: str | None = None,
        workflow_id: UUID | None = None,
        limit: int = 50,
    ) -> list[MemoryRecord]:
        """List memory records matching the given filters."""

    @abstractmethod
    async def delete(
        self,
        *,
        scope: MemoryScope,
        namespace: str,
        key: str,
        workflow_id: UUID | None = None,
    ) -> bool:
        """Delete a memory record if present."""

    @abstractmethod
    async def clear_scope(
        self,
        *,
        scope: MemoryScope,
        namespace: str | None = None,
        workflow_id: UUID | None = None,
    ) -> int:
        """Clear records within a scope/namespace and return deleted count."""

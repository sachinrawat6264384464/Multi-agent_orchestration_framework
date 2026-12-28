"""In-memory and PostgreSQL-backed MemoryStore implementations with secret redaction."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, select

from agentflow.database.models import MemoryEntryModel
from agentflow.memory.base import MemoryRecord, MemoryScope, MemoryStore
from agentflow.observability import redact_value

if TYPE_CHECKING:
    from uuid import UUID

    from agentflow.database.connection import DatabaseManager


def _sanitize_record(record: MemoryRecord) -> MemoryRecord:
    """Redact any sensitive keys or inline secrets before persisting memory."""
    clean_value = redact_value(record.value)
    clean_meta = redact_value(record.metadata)
    return record.model_copy(
        update={
            "value": clean_value if isinstance(clean_value, dict) else {"value": clean_value},
            "metadata": clean_meta if isinstance(clean_meta, dict) else {},
            "updated_at": datetime.now(UTC),
        }
    )


class InMemoryStore(MemoryStore):
    """Lightweight in-process MemoryStore for local usage and unit testing."""

    def __init__(self) -> None:
        self._entries: dict[tuple[MemoryScope, str, str, str], MemoryRecord] = {}

    @staticmethod
    def _key(
        scope: MemoryScope, namespace: str, key: str, workflow_id: UUID | None
    ) -> tuple[MemoryScope, str, str, str]:
        return (scope, namespace, key, str(workflow_id) if workflow_id else "")

    async def save(self, record: MemoryRecord) -> MemoryRecord:
        sanitized = _sanitize_record(record)
        k = self._key(sanitized.scope, sanitized.namespace, sanitized.key, sanitized.workflow_id)
        self._entries[k] = sanitized
        return sanitized

    async def get(
        self,
        *,
        scope: MemoryScope,
        namespace: str,
        key: str,
        workflow_id: UUID | None = None,
    ) -> MemoryRecord | None:
        return self._entries.get(self._key(scope, namespace, key, workflow_id))

    async def query(
        self,
        *,
        scope: MemoryScope,
        namespace: str | None = None,
        workflow_id: UUID | None = None,
        limit: int = 50,
    ) -> list[MemoryRecord]:
        results: list[MemoryRecord] = []
        for rec in self._entries.values():
            if rec.scope != scope:
                continue
            if namespace is not None and rec.namespace != namespace:
                continue
            if workflow_id is not None and rec.workflow_id != workflow_id:
                continue
            results.append(rec)
            if len(results) >= limit:
                break
        return results

    async def delete(
        self,
        *,
        scope: MemoryScope,
        namespace: str,
        key: str,
        workflow_id: UUID | None = None,
    ) -> bool:
        k = self._key(scope, namespace, key, workflow_id)
        return self._entries.pop(k, None) is not None

    async def clear_scope(
        self,
        *,
        scope: MemoryScope,
        namespace: str | None = None,
        workflow_id: UUID | None = None,
    ) -> int:
        to_delete = [
            k
            for k, rec in self._entries.items()
            if rec.scope == scope
            and (namespace is None or rec.namespace == namespace)
            and (workflow_id is None or rec.workflow_id == workflow_id)
        ]
        for k in to_delete:
            del self._entries[k]
        return len(to_delete)


class PostgresMemoryStore(MemoryStore):
    """PostgreSQL-backed persistent MemoryStore using `memory_entries`."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    async def save(self, record: MemoryRecord) -> MemoryRecord:
        sanitized = _sanitize_record(record)
        async with self._db.session() as session:
            stmt = select(MemoryEntryModel).where(
                MemoryEntryModel.scope == sanitized.scope.value,
                MemoryEntryModel.namespace == sanitized.namespace,
                MemoryEntryModel.entry_key == sanitized.key,
            )
            if sanitized.workflow_id is not None:
                stmt = stmt.where(MemoryEntryModel.workflow_id == sanitized.workflow_id)
            else:
                stmt = stmt.where(MemoryEntryModel.workflow_id.is_(None))

            existing = (await session.execute(stmt)).scalar_one_or_none()
            if existing is None:
                model = MemoryEntryModel(
                    id=sanitized.id,
                    workflow_id=sanitized.workflow_id,
                    scope=sanitized.scope.value,
                    namespace=sanitized.namespace,
                    entry_key=sanitized.key,
                    value=sanitized.value,
                    metadata_json=sanitized.metadata,
                )
                session.add(model)
            else:
                existing.value = sanitized.value
                existing.metadata_json = sanitized.metadata
                existing.updated_at = sanitized.updated_at
                sanitized = sanitized.model_copy(update={"id": existing.id})
        return sanitized

    async def get(
        self,
        *,
        scope: MemoryScope,
        namespace: str,
        key: str,
        workflow_id: UUID | None = None,
    ) -> MemoryRecord | None:
        async with self._db.session() as session:
            stmt = select(MemoryEntryModel).where(
                MemoryEntryModel.scope == scope.value,
                MemoryEntryModel.namespace == namespace,
                MemoryEntryModel.entry_key == key,
            )
            if workflow_id is not None:
                stmt = stmt.where(MemoryEntryModel.workflow_id == workflow_id)
            else:
                stmt = stmt.where(MemoryEntryModel.workflow_id.is_(None))
            row = (await session.execute(stmt)).scalar_one_or_none()
            return _row_to_record(row) if row is not None else None

    async def query(
        self,
        *,
        scope: MemoryScope,
        namespace: str | None = None,
        workflow_id: UUID | None = None,
        limit: int = 50,
    ) -> list[MemoryRecord]:
        async with self._db.session() as session:
            stmt = select(MemoryEntryModel).where(MemoryEntryModel.scope == scope.value)
            if namespace is not None:
                stmt = stmt.where(MemoryEntryModel.namespace == namespace)
            if workflow_id is not None:
                stmt = stmt.where(MemoryEntryModel.workflow_id == workflow_id)
            stmt = stmt.order_by(MemoryEntryModel.updated_at.desc()).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
            return [_row_to_record(row) for row in rows]

    async def delete(
        self,
        *,
        scope: MemoryScope,
        namespace: str,
        key: str,
        workflow_id: UUID | None = None,
    ) -> bool:
        async with self._db.session() as session:
            stmt = delete(MemoryEntryModel).where(
                MemoryEntryModel.scope == scope.value,
                MemoryEntryModel.namespace == namespace,
                MemoryEntryModel.entry_key == key,
            )
            if workflow_id is not None:
                stmt = stmt.where(MemoryEntryModel.workflow_id == workflow_id)
            else:
                stmt = stmt.where(MemoryEntryModel.workflow_id.is_(None))
            res = await session.execute(stmt)
            return bool(res.rowcount)  # type: ignore[attr-defined]

    async def clear_scope(
        self,
        *,
        scope: MemoryScope,
        namespace: str | None = None,
        workflow_id: UUID | None = None,
    ) -> int:
        async with self._db.session() as session:
            stmt = delete(MemoryEntryModel).where(MemoryEntryModel.scope == scope.value)
            if namespace is not None:
                stmt = stmt.where(MemoryEntryModel.namespace == namespace)
            if workflow_id is not None:
                stmt = stmt.where(MemoryEntryModel.workflow_id == workflow_id)
            res = await session.execute(stmt)
            return int(res.rowcount or 0)  # type: ignore[attr-defined]


def _row_to_record(row: MemoryEntryModel) -> MemoryRecord:
    val: dict[str, Any] = dict(row.value) if isinstance(row.value, dict) else {"value": row.value}
    return MemoryRecord(
        id=row.id,
        scope=MemoryScope(row.scope),
        namespace=row.namespace,
        key=row.entry_key,
        value=val,
        workflow_id=row.workflow_id,
        metadata=dict(row.metadata_json or {}),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )

"""PostgreSQL-backed LangGraph checkpoint saver via SQLAlchemy 2.0."""

from __future__ import annotations

import asyncio
import base64
from typing import TYPE_CHECKING, Any

from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    PendingWrite,
    writes_sort_key,
)
from sqlalchemy import delete, desc, select

from agentflow.database.models import WorkflowCheckpointModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence

    from langchain_core.runnables import RunnableConfig

    from agentflow.database.connection import DatabaseManager


class DatabaseCheckpointer(BaseCheckpointSaver[int]):
    """Persistent LangGraph checkpointer backed by `workflow_checkpoints`."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        super().__init__()
        self._db = db_manager

    # ------------------------------------------------------------------
    # Async API (used by LangGraph ainvoke / aget_state / Resume)
    # ------------------------------------------------------------------

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Fetch the target or latest checkpoint tuple for a workflow thread."""
        configurable = config.get("configurable", {})
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = configurable.get("checkpoint_id")

        async with self._db.session() as session:
            stmt = select(WorkflowCheckpointModel).where(
                WorkflowCheckpointModel.thread_id == thread_id,
                WorkflowCheckpointModel.checkpoint_ns == checkpoint_ns,
            )
            if checkpoint_id is not None:
                stmt = stmt.where(WorkflowCheckpointModel.checkpoint_id == str(checkpoint_id))
            else:
                stmt = stmt.order_by(desc(WorkflowCheckpointModel.created_at)).limit(1)

            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            return self._row_to_tuple(row)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,  # noqa: A002
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """Yield stored checkpoint tuples matching the optional filters."""
        async with self._db.session() as session:
            stmt = select(WorkflowCheckpointModel)
            if config is not None:
                configurable = config.get("configurable", {})
                if "thread_id" in configurable:
                    stmt = stmt.where(
                        WorkflowCheckpointModel.thread_id == str(configurable["thread_id"])
                    )
                if "checkpoint_ns" in configurable:
                    stmt = stmt.where(
                        WorkflowCheckpointModel.checkpoint_ns == str(configurable["checkpoint_ns"])
                    )
                if "checkpoint_id" in configurable:
                    stmt = stmt.where(
                        WorkflowCheckpointModel.checkpoint_id == str(configurable["checkpoint_id"])
                    )
            if before is not None:
                before_id = before.get("configurable", {}).get("checkpoint_id")
                if before_id is not None:
                    stmt = stmt.where(WorkflowCheckpointModel.checkpoint_id < str(before_id))

            stmt = stmt.order_by(desc(WorkflowCheckpointModel.created_at))
            if limit is not None:
                stmt = stmt.limit(limit)

            rows = (await session.execute(stmt)).scalars().all()

        for row in rows:
            tup = self._row_to_tuple(row)
            if filter and not _matches_metadata_filter(tup.metadata, filter):
                continue
            yield tup

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Persist a checkpoint snapshot atomically."""
        configurable = config.get("configurable", {})
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        parent_checkpoint_id = configurable.get("checkpoint_id")
        checkpoint_id = str(checkpoint["id"])

        cp_type, cp_bytes = self.serde.dumps_typed(checkpoint)
        meta_type, meta_bytes = self.serde.dumps_typed(metadata)

        async with self._db.session() as session:
            existing = (
                await session.execute(
                    select(WorkflowCheckpointModel).where(
                        WorkflowCheckpointModel.thread_id == thread_id,
                        WorkflowCheckpointModel.checkpoint_ns == checkpoint_ns,
                        WorkflowCheckpointModel.checkpoint_id == checkpoint_id,
                    )
                )
            ).scalar_one_or_none()

            if existing is None:
                session.add(
                    WorkflowCheckpointModel(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=checkpoint_id,
                        parent_checkpoint_id=(
                            str(parent_checkpoint_id) if parent_checkpoint_id else None
                        ),
                        checkpoint_type=cp_type,
                        checkpoint_blob=cp_bytes,
                        metadata_type=meta_type,
                        metadata_blob=meta_bytes,
                        channel_versions=dict(new_versions),
                        pending_writes=[],
                    )
                )
            else:
                existing.checkpoint_type = cp_type
                existing.checkpoint_blob = cp_bytes
                existing.metadata_type = meta_type
                existing.metadata_blob = meta_bytes
                existing.channel_versions = dict(new_versions)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Persist intermediate superstep writes attached to a checkpoint."""
        configurable = config.get("configurable", {})
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(configurable["checkpoint_id"])

        async with self._db.session() as session:
            row = (
                await session.execute(
                    select(WorkflowCheckpointModel).where(
                        WorkflowCheckpointModel.thread_id == thread_id,
                        WorkflowCheckpointModel.checkpoint_ns == checkpoint_ns,
                        WorkflowCheckpointModel.checkpoint_id == checkpoint_id,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                return

            existing_writes = list(row.pending_writes or [])
            by_key: dict[tuple[str, int], dict[str, Any]] = {
                (str(w["task_id"]), int(w["idx"])): w for w in existing_writes
            }

            for seq_idx, (channel, value) in enumerate(writes):
                write_idx = WRITES_IDX_MAP.get(channel, seq_idx)
                key = (task_id, write_idx)
                if write_idx >= 0 and key in by_key:
                    continue
                val_type, val_bytes = self.serde.dumps_typed(value)
                by_key[key] = {
                    "task_id": task_id,
                    "task_path": task_path,
                    "idx": write_idx,
                    "channel": channel,
                    "value_type": val_type,
                    "value_b64": base64.b64encode(val_bytes).decode("ascii"),
                }

            row.pending_writes = list(by_key.values())

    async def adelete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints belonging to a thread."""
        async with self._db.session() as session:
            await session.execute(
                delete(WorkflowCheckpointModel).where(
                    WorkflowCheckpointModel.thread_id == str(thread_id)
                )
            )

    # ------------------------------------------------------------------
    # Sync fallbacks (delegating cleanly when invoked outside event loop)
    # ------------------------------------------------------------------

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return asyncio.run(self.aget_tuple(config))

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,  # noqa: A002
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        async def _collect() -> list[CheckpointTuple]:
            return [
                item
                async for item in self.alist(config, filter=filter, before=before, limit=limit)
            ]

        return iter(asyncio.run(_collect()))

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return asyncio.run(self.aput(config, checkpoint, metadata, new_versions))

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        asyncio.run(self.aput_writes(config, writes, task_id, task_path))

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def _row_to_tuple(self, row: WorkflowCheckpointModel) -> CheckpointTuple:
        checkpoint: Checkpoint = self.serde.loads_typed(
            (row.checkpoint_type, row.checkpoint_blob)
        )
        metadata: CheckpointMetadata = self.serde.loads_typed(
            (row.metadata_type, row.metadata_blob)
        )
        sorted_writes = sorted(
            row.pending_writes or [],
            key=lambda w: writes_sort_key(
                str(w.get("task_path", "")),
                str(w.get("task_id", "")),
                int(w.get("idx", 0)),
            ),
        )
        pending: list[PendingWrite] = []
        for w in sorted_writes:
            raw_bytes = base64.b64decode(str(w["value_b64"]).encode("ascii"))
            val = self.serde.loads_typed((str(w["value_type"]), raw_bytes))
            pending.append((str(w["task_id"]), str(w["channel"]), val))

        parent_cfg: RunnableConfig | None = None
        if row.parent_checkpoint_id is not None:
            parent_cfg = {
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.parent_checkpoint_id,
                }
            }

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_cfg,
            pending_writes=pending,
        )


def _matches_metadata_filter(
    metadata: CheckpointMetadata, filter_dict: dict[str, Any]
) -> bool:
    return all(metadata.get(k) == v for k, v in filter_dict.items())

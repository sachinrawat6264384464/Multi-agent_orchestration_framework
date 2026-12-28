"""Deterministic agent communication router and persistent message history."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import select

from agentflow.communication.messages import AgentMessage, MessageType
from agentflow.database.models import AgentMessageModel
from agentflow.exceptions import CommunicationError
from agentflow.observability import get_logger, redact_value

if TYPE_CHECKING:
    from agentflow.database.connection import DatabaseManager

_logger = get_logger(__name__)


class CommunicationManager:
    """Routes and records structured messages between agents without LLM calls."""

    def __init__(self, *, db_manager: DatabaseManager | None = None) -> None:
        self._db = db_manager
        self._history: dict[str, list[AgentMessage]] = {}

    async def send(
        self,
        *,
        sender_agent: str,
        receiver_agent: str,
        workflow_id: UUID,
        task_id: str,
        message_type: MessageType,
        content: dict[str, Any],
        correlation_id: str | None = None,
    ) -> AgentMessage:
        """Validate, redact secrets, route, and record an `AgentMessage`."""
        try:
            sanitized = redact_value(content)
            msg = AgentMessage(
                sender_agent=sender_agent,
                receiver_agent=receiver_agent,
                workflow_id=workflow_id,
                task_id=task_id,
                message_type=message_type,
                content=sanitized if isinstance(sanitized, dict) else {"value": sanitized},
                correlation_id=correlation_id,
            )
        except Exception as exc:
            raise CommunicationError(
                f"Failed to construct agent message: {exc}",
                cause=exc,
            ) from exc

        wf_key = str(workflow_id)
        self._history.setdefault(wf_key, []).append(msg)

        if self._db is not None:
            async with self._db.session() as session:
                session.add(
                    AgentMessageModel(
                        workflow_id=msg.workflow_id,
                        message_id=str(msg.message_id),
                        sender_agent=msg.sender_agent,
                        receiver_agent=msg.receiver_agent,
                        task_id=msg.task_id,
                        message_type=msg.message_type.value,
                        content=msg.content,
                        correlation_id=msg.correlation_id,
                    )
                )

        _logger.debug(
            "agent_message_routed",
            sender=sender_agent,
            receiver=receiver_agent,
            message_type=message_type.value,
        )
        return msg

    async def get_history(
        self,
        workflow_id: UUID,
        *,
        message_type: MessageType | None = None,
        receiver_agent: str | None = None,
    ) -> list[AgentMessage]:
        """Return communication history for a workflow from DB or memory."""
        if self._db is not None:
            async with self._db.session() as session:
                stmt = select(AgentMessageModel).where(
                    AgentMessageModel.workflow_id == workflow_id
                )
                if message_type is not None:
                    stmt = stmt.where(AgentMessageModel.message_type == message_type.value)
                if receiver_agent is not None:
                    stmt = stmt.where(AgentMessageModel.receiver_agent == receiver_agent)
                stmt = stmt.order_by(AgentMessageModel.created_at.asc())
                rows = (await session.execute(stmt)).scalars().all()
                return [
                    AgentMessage(
                        message_id=UUID(row.message_id),
                        sender_agent=row.sender_agent,
                        receiver_agent=row.receiver_agent,
                        workflow_id=row.workflow_id,
                        task_id=row.task_id,
                        message_type=MessageType(row.message_type),
                        content=dict(row.content or {}),
                        timestamp=row.created_at,
                        correlation_id=row.correlation_id,
                    )
                    for row in rows
                ]

        entries = list(self._history.get(str(workflow_id), []))
        if message_type is not None:
            entries = [m for m in entries if m.message_type == message_type]
        if receiver_agent is not None:
            entries = [m for m in entries if m.receiver_agent == receiver_agent]
        return entries

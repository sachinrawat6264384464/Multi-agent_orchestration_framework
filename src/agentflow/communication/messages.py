"""Standardized agent-to-agent communication schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class MessageType(StrEnum):
    """Supported agent-to-agent communication message types."""

    TASK_ASSIGNMENT = "task_assignment"
    RESULT = "result"
    STATUS_UPDATE = "status_update"
    ERROR = "error"
    REVIEW_FEEDBACK = "review_feedback"
    APPROVAL = "approval"


class AgentMessage(BaseModel):
    """Validated protocol envelope for all agent-to-agent communication."""

    message_id: UUID = Field(default_factory=uuid4)
    sender_agent: str = Field(min_length=1, max_length=64)
    receiver_agent: str = Field(min_length=1, max_length=64)
    workflow_id: UUID
    task_id: str = Field(min_length=1, max_length=128)
    message_type: MessageType
    content: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    correlation_id: str | None = None

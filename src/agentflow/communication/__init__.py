"""Agent-to-agent communication protocol and manager."""

from agentflow.communication.manager import CommunicationManager
from agentflow.communication.messages import AgentMessage, MessageType

__all__ = [
    "AgentMessage",
    "CommunicationManager",
    "MessageType",
]

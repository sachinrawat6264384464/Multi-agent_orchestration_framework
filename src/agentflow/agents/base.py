"""Base agent interfaces, execution context, and LLM invocation helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import UUID

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentflow.integrations.llm import LLMCallMetadata, invoke_structured_model
from agentflow.security.prompt_guard import fence_untrusted_data

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)

ToolRunner = Callable[[str, dict[str, Any], str], Awaitable[dict[str, Any]]]


class AgentRole(StrEnum):
    """Canonical specialized agent roles in AgentFlow."""

    PLANNER = "planner"
    RESEARCHER = "researcher"
    DEVELOPER = "developer"
    REVIEWER = "reviewer"
    GMAIL = "gmail"
    WHATSAPP = "whatsapp"
    DISPATCHER = "dispatcher"
    CUSTOM = "custom"


class AgentExecutionContext(BaseModel):
    """Input context passed to an agent for a single execution step."""

    workflow_id: UUID
    task_id: str
    subtask_id: str | None = None
    user_input: str
    instruction: str
    context_data: dict[str, Any] = Field(default_factory=dict)
    shared_memory: dict[str, Any] = Field(default_factory=dict)
    agent_memory: dict[str, Any] = Field(default_factory=dict)
    previous_outputs: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str | None = None


class AgentDescriptor(BaseModel):
    """Public metadata describing a registered agent."""

    name: str
    role: AgentRole
    description: str
    allowed_tools: list[str] = Field(default_factory=list)


class BaseAgent(ABC):
    """Abstract base class for all AgentFlow specialized and custom agents."""

    name: str
    role: AgentRole
    description: str
    allowed_tools: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        model: BaseChatModel | None = None,
        tool_runner: ToolRunner | None = None,
        provider_label: str = "configured",
        model_label: str = "default",
    ) -> None:
        self._model = model
        self._tool_runner = tool_runner
        self._provider_label = provider_label
        self._model_label = model_label
        self.last_call_metadata: LLMCallMetadata | None = None

    @property
    def model(self) -> BaseChatModel | None:
        """Return the configured LangChain chat model, if any."""
        return self._model

    def bind_model(
        self,
        model: BaseChatModel,
        *,
        provider_label: str = "configured",
        model_label: str = "default",
    ) -> None:
        """Attach or replace the provider-independent LangChain chat model."""
        self._model = model
        self._provider_label = provider_label
        self._model_label = model_label

    def bind_tool_runner(self, tool_runner: ToolRunner) -> None:
        """Attach an authorized tool execution callback."""
        self._tool_runner = tool_runner

    def descriptor(self) -> AgentDescriptor:
        """Return serializable metadata describing this agent."""
        return AgentDescriptor(
            name=self.name,
            role=self.role,
            description=self.description,
            allowed_tools=list(self.allowed_tools),
        )

    def build_messages(
        self,
        *,
        system_prompt: str,
        context: AgentExecutionContext,
        extra_sections: dict[str, Any] | None = None,
    ) -> list[BaseMessage]:
        """Construct trusted system messages separated from fenced untrusted data."""
        parts = [
            f"Task ID: {context.task_id}",
            f"Subtask ID: {context.subtask_id or 'root'}",
            fence_untrusted_data("user_input", context.user_input),
            fence_untrusted_data("instruction", context.instruction),
        ]
        if context.context_data:
            parts.append(fence_untrusted_data("context_data", context.context_data))
        if context.previous_outputs:
            parts.append(fence_untrusted_data("previous_outputs", context.previous_outputs))
        if context.shared_memory:
            parts.append(fence_untrusted_data("shared_memory", context.shared_memory))
        if context.agent_memory:
            parts.append(fence_untrusted_data("agent_memory", context.agent_memory))
        if extra_sections:
            for label, value in extra_sections.items():
                parts.append(fence_untrusted_data(label, value))

        return [
            SystemMessage(content=system_prompt),
            HumanMessage(content="\n\n".join(parts)),
        ]

    async def invoke_structured(
        self,
        *,
        messages: list[BaseMessage],
        schema: type[SchemaT],
    ) -> SchemaT:
        """Invoke the bound chat model and return validated structured output."""
        if self._model is None:
            raise RuntimeError(
                f"Agent '{self.name}' has no bound LLM model. "
                "Pass `model=...` or call `bind_model(...)`."
            )
        parsed, metadata = await invoke_structured_model(
            self._model,
            messages,
            schema,
            provider_label=self._provider_label,
            model_label=self._model_label,
        )
        self.last_call_metadata = metadata
        return parsed

    @abstractmethod
    async def execute(self, context: AgentExecutionContext) -> BaseModel:
        """Execute the agent's task and return a validated Pydantic output."""

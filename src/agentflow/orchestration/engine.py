"""Public AgentFlow orchestration facade."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from langgraph.types import Command
from pydantic import SecretStr

from agentflow.agents import (
    AutomationDispatcherAgent,
    BaseAgent,
    DeveloperAgent,
    EvaluationCriteria,
    GmailAgent,
    PlannerAgent,
    ResearcherAgent,
    ReviewerAgent,
    WhatsAppAgent,
)
from agentflow.config import AgentFlowSettings, get_settings
from agentflow.integrations import configure_langsmith, create_chat_model_from_settings
from agentflow.memory import MemoryManager
from agentflow.observability import MetricsRegistry
from agentflow.orchestration.execution import ExecutionEngine
from agentflow.orchestration.graph import build_orchestration_graph
from agentflow.orchestration.nodes import EventCallback, OrchestrationNodes
from agentflow.orchestration.state import (
    ApprovalStatus,
    ExecutionStatus,
    WorkflowRunResult,
    create_initial_state,
)
from agentflow.orchestration.subgraphs import build_communication_subgraph
from agentflow.tools import (
    BaseTool,
    CalculatorTool,
    DocumentReaderTool,
    FileReaderTool,
    GmailTool,
    PythonAnalysisTool,
    ToolRegistry,
    WebSearchTool,
    WhatsAppTool,
)

if TYPE_CHECKING:
    from uuid import UUID

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph


class AgentFlow:
    """High-level public entry point for running multi-agent workflows."""

    def __init__(
        self,
        *,
        model: BaseChatModel | None = None,
        model_provider: str | None = None,
        model_name: str | None = None,
        database_url: str | None = None,
        settings: AgentFlowSettings | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        agents: dict[str, BaseAgent] | None = None,
        tool_registry: ToolRegistry | None = None,
        memory_manager: MemoryManager | None = None,
        execution_engine: ExecutionEngine | None = None,
        metrics: MetricsRegistry | None = None,
        evaluation_criteria: EvaluationCriteria | None = None,
        event_callback: EventCallback | None = None,
        custom_graph: CompiledStateGraph[Any, Any, Any, Any] | None = None,
    ) -> None:
        base_settings = settings or get_settings()
        updates: dict[str, Any] = {}
        if model_provider is not None:
            updates["model_provider"] = model_provider
        if model_name is not None:
            updates["model_name"] = model_name
        if database_url is not None:
            updates["database_url"] = SecretStr(database_url)
        self.settings = base_settings.model_copy(update=updates) if updates else base_settings

        configure_langsmith(self.settings)

        self._model = model
        self._checkpointer = checkpointer
        self._event_callback = event_callback
        self.tool_registry = tool_registry or self._default_tool_registry()
        self.memory_manager = memory_manager or MemoryManager()
        self.metrics = metrics or MetricsRegistry()
        self.execution_engine = execution_engine or ExecutionEngine(
            task_timeout_seconds=self.settings.task_timeout_seconds,
            max_retries=self.settings.max_retries,
            retry_base_delay_seconds=self.settings.retry_base_delay_seconds,
            retry_max_delay_seconds=self.settings.retry_max_delay_seconds,
        )
        self._agents: dict[str, BaseAgent] = (
            dict(agents)
            if agents is not None
            else self._default_agents(evaluation_criteria=evaluation_criteria)
        )
        self._bind_agents()

        self._nodes = OrchestrationNodes(
            agents=self._agents,
            settings=self.settings,
            event_callback=self._event_callback,
        )
        self.communication_subgraph = build_communication_subgraph(
            agents=self._agents,
            tool_registry=self.tool_registry,
            settings=self.settings,
        )
        self._graph = (
            custom_graph
            if custom_graph is not None
            else build_orchestration_graph(
                self._nodes,
                settings=self.settings,
                checkpointer=self._checkpointer,
                communication_subgraph=self.communication_subgraph,
            )
        )

    def _default_tool_registry(self) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        registry.register(WebSearchTool())
        registry.register(DocumentReaderTool())
        registry.register(FileReaderTool())
        registry.register(
            PythonAnalysisTool(allow_execution=self.settings.allow_code_execution)
        )
        registry.register(GmailTool())
        registry.register(WhatsAppTool())
        return registry

    def _default_agents(
        self, *, evaluation_criteria: EvaluationCriteria | None = None
    ) -> dict[str, BaseAgent]:
        return {
            "planner": PlannerAgent(),
            "researcher": ResearcherAgent(),
            "developer": DeveloperAgent(
                require_approval_by_default=self.settings.require_approval_for_code_execution
            ),
            "reviewer": ReviewerAgent(criteria=evaluation_criteria),
            "gmail": GmailAgent(),
            "whatsapp": WhatsAppAgent(),
            "dispatcher": AutomationDispatcherAgent(),
        }

    def _ensure_model(self) -> BaseChatModel:
        if self._model is None:
            self._model = create_chat_model_from_settings(self.settings)
        return self._model

    async def _run_tool_for_agent(
        self, tool_name: str, arguments: dict[str, Any], agent_name: str
    ) -> dict[str, Any]:
        agent = self._agents.get(agent_name)
        result = await self.tool_registry.execute(
            tool_name,
            arguments,
            agent_name=agent_name,
            agent_role=agent.role.value if agent else None,
            allowed_tools=agent.allowed_tools if agent else None,
        )
        return result.model_dump()

    def _bind_agents(self) -> None:
        for agent in self._agents.values():
            agent.bind_tool_runner(self._run_tool_for_agent)
            if self._model is not None and agent.model is None:
                agent.bind_model(
                    self._model,
                    provider_label=self.settings.model_provider,
                    model_label=self.settings.model_name,
                )

    def _bind_model_if_needed(self) -> None:
        self._bind_agents()

    def register_agent(self, agent: BaseAgent) -> None:
        """Register or replace an agent and bind the framework model and tools."""
        agent.bind_tool_runner(self._run_tool_for_agent)
        if agent.model is None and self._model is not None:
            agent.bind_model(
                self._model,
                provider_label=self.settings.model_provider,
                model_label=self.settings.model_name,
            )
        self._agents[agent.name] = agent

    def register_tool(self, tool: BaseTool[Any, Any], *, overwrite: bool = False) -> None:
        """Register a custom tool into the framework's `ToolRegistry`."""
        self.tool_registry.register(tool, overwrite=overwrite)

    def list_agents(self) -> list[dict[str, Any]]:
        """Return descriptors for all registered agents."""
        return [agent.descriptor().model_dump() for agent in self._agents.values()]

    async def run(
        self,
        user_input: str,
        *,
        workflow_id: UUID | str | None = None,
        task_id: str | None = None,
        context_data: dict[str, Any] | None = None,
        correlation_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> WorkflowRunResult:
        """Execute a multi-agent workflow from start to completion or interrupt."""
        self._ensure_model()
        self._bind_model_if_needed()

        initial_state = create_initial_state(
            user_input,
            workflow_id=workflow_id,
            task_id=task_id,
            correlation_id=correlation_id,
            context_data=context_data,
        )
        wf_id = initial_state["workflow_id"]
        config: RunnableConfig = {
            "configurable": {"thread_id": wf_id},
            "recursion_limit": self.settings.recursion_limit,
        }

        async def _invoke() -> dict[str, Any]:
            return await self._graph.ainvoke(initial_state, config=config)

        start = time.perf_counter()
        raw_result = await self.execution_engine.execute_async(
            wf_id,
            _invoke,
            idempotency_key=idempotency_key,
            timeout_seconds=self.settings.task_timeout_seconds,
            max_retries=0,
        )
        duration_ms = (time.perf_counter() - start) * 1000.0
        result = self._to_run_result(wf_id, raw_result)
        self._record_run_metrics(result, duration_ms=duration_ms)
        return result

    def run_sync(
        self,
        user_input: str,
        *,
        workflow_id: UUID | str | None = None,
        task_id: str | None = None,
        context_data: dict[str, Any] | None = None,
        correlation_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> WorkflowRunResult:
        """Synchronous convenience wrapper around `AgentFlow.run`."""
        return self.execution_engine.execute_sync(
            str(workflow_id or "sync_run"),
            lambda: self.run(
                user_input,
                workflow_id=workflow_id,
                task_id=task_id,
                context_data=context_data,
                correlation_id=correlation_id,
                idempotency_key=idempotency_key,
            ),
        )

    async def cancel(self, workflow_id: UUID | str) -> bool:
        """Attempt graceful cancellation of an active workflow execution."""
        return await self.execution_engine.cancel(str(workflow_id))

    async def resume(
        self,
        workflow_id: UUID | str,
        *,
        resume_payload: dict[str, Any],
    ) -> WorkflowRunResult:
        """Resume an interrupted workflow with human approval or external input."""
        self._ensure_model()
        self._bind_model_if_needed()

        wf_id = str(workflow_id)
        config: RunnableConfig = {
            "configurable": {"thread_id": wf_id},
            "recursion_limit": self.settings.recursion_limit,
        }
        start = time.perf_counter()
        raw_result = await self.execution_engine.execute_async(
            wf_id,
            lambda: self._graph.ainvoke(Command(resume=resume_payload), config=config),
            timeout_seconds=self.settings.task_timeout_seconds,
            max_retries=0,
        )
        duration_ms = (time.perf_counter() - start) * 1000.0
        result = self._to_run_result(wf_id, raw_result)
        self._record_run_metrics(result, duration_ms=duration_ms)
        return result

    def _record_run_metrics(self, result: WorkflowRunResult, *, duration_ms: float) -> None:
        self.metrics.record_workflow(
            status=result.status.value,
            duration_ms=duration_ms,
            retry_count=result.retry_count,
        )
        if result.review_results:
            latest_score = result.review_results[-1].get("score")
            if isinstance(latest_score, (int, float)):
                self.metrics.record_review_score(float(latest_score))
        for agent in self._agents.values():
            meta = agent.last_call_metadata
            if meta is not None:
                self.metrics.record_llm_call(
                    latency_ms=meta.latency_ms,
                    input_tokens=meta.token_usage.input_tokens,
                    output_tokens=meta.token_usage.output_tokens,
                    total_tokens=meta.token_usage.total_tokens,
                )

    async def get_state(self, workflow_id: UUID | str) -> dict[str, Any] | None:
        """Return the latest checkpointed state values for a workflow."""
        config: RunnableConfig = {"configurable": {"thread_id": str(workflow_id)}}
        snapshot = await self._graph.aget_state(config)
        if snapshot is None or not snapshot.values:
            return None
        return dict(snapshot.values)

    def _to_run_result(
        self, workflow_id: str, raw_result: dict[str, Any]
    ) -> WorkflowRunResult:
        interrupted = "__interrupt__" in raw_result
        status = (
            ExecutionStatus.WAITING_FOR_APPROVAL
            if interrupted
            else ExecutionStatus(
                raw_result.get("execution_status", ExecutionStatus.COMPLETED.value)
            )
        )
        approval_status = ApprovalStatus(
            raw_result.get("approval_status", ApprovalStatus.NONE.value)
        )
        return WorkflowRunResult(
            workflow_id=raw_result.get("workflow_id", workflow_id),
            task_id=raw_result.get("task_id", ""),
            status=status,
            approval_status=approval_status,
            final_response=raw_result.get("final_response"),
            agent_outputs=dict(raw_result.get("agent_outputs") or {}),
            review_results=list(raw_result.get("review_results") or []),
            error_details=raw_result.get("error_details"),
            retry_count=int(raw_result.get("retry_count", 0)),
            iteration_count=int(raw_result.get("iteration_count", 0)),
            timestamps=dict(raw_result.get("timestamps") or {}),
        )

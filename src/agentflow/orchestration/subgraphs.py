"""LangGraph Subgraph for automated Gmail, WhatsApp, and Dispatcher orchestration."""

from __future__ import annotations

import asyncio
import operator
from typing import TYPE_CHECKING, Annotated, Any, TypedDict
from uuid import UUID, uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from agentflow.agents import AgentExecutionContext, BaseAgent
from agentflow.agents.schemas import (
    ChannelType,
    DispatcherPlan,
    GmailAgentReport,
    WhatsAppAgentReport,
)
from agentflow.exceptions import ErrorCode
from agentflow.observability import bind_observability_context, get_logger
from agentflow.orchestration.state import (
    _merge_dicts,
    _merge_unique_list,
    build_transition_record,
    utc_iso_now,
)

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

    from agentflow.config import AgentFlowSettings
    from agentflow.tools import ToolRegistry

_logger = get_logger(__name__)


def _merge_lists(
    left: list[dict[str, Any]] | None, right: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    return [*(left or []), *(right or [])]


class CommunicationSubgraphState(TypedDict, total=False):
    """Typed state for the Gmail / WhatsApp / Dispatcher LangGraph Subgraph."""

    # Parent-compatible keys
    workflow_id: str
    task_id: str
    correlation_id: str
    user_input: str
    context_data: dict[str, Any]
    current_subtask: dict[str, Any] | None

    agent_outputs: Annotated[dict[str, Any], _merge_dicts]
    completed_subtasks: Annotated[list[str], _merge_unique_list]
    intermediate_messages: Annotated[list[dict[str, Any]], operator.add]
    execution_history: Annotated[list[dict[str, Any]], operator.add]
    tool_results: Annotated[list[dict[str, Any]], operator.add]
    subtask_errors: Annotated[list[dict[str, Any]], operator.add]

    # Subgraph-private internal keys
    comm_dispatcher_plan: dict[str, Any] | None
    comm_routes: list[dict[str, Any]]
    comm_gmail_drafts: Annotated[list[dict[str, Any]], _merge_lists]
    comm_whatsapp_drafts: Annotated[list[dict[str, Any]], _merge_lists]
    comm_approval_decision: dict[str, Any] | None
    comm_delivery_results: Annotated[list[dict[str, Any]], _merge_lists]
    comm_status: str


class CommunicationSubgraphNodes:
    """Cohesive LangGraph nodes powering multi-channel Gmail/WhatsApp automation."""

    def __init__(
        self,
        *,
        agents: dict[str, BaseAgent],
        tool_registry: ToolRegistry,
        settings: AgentFlowSettings,
    ) -> None:
        self._agents = agents
        self._tools = tool_registry
        self._settings = settings

    async def dispatch_analyze(self, state: CommunicationSubgraphState) -> dict[str, Any]:
        """Run `AutomationDispatcherAgent` to decide Gmail/WhatsApp routing."""
        subtask = state.get("current_subtask") or {}
        subtask_id = str(subtask.get("id") or "communication_automation")
        instruction = str(subtask.get("description") or state.get("user_input", ""))
        wf_id = state.get("workflow_id") or str(uuid4())
        task_id = state.get("task_id") or f"task_{wf_id[:8]}"

        dispatcher = self._agents.get("dispatcher")
        if dispatcher is None:
            return {
                "comm_status": "failed",
                "subtask_errors": [
                    {
                        "subtask_id": subtask_id,
                        "error_code": ErrorCode.WORKFLOW_EXECUTION_ERROR.value,
                        "message": "AutomationDispatcherAgent is not registered.",
                        "retryable": False,
                    }
                ],
            }

        ctx = AgentExecutionContext(
            workflow_id=UUID(wf_id),
            task_id=task_id,
            subtask_id=subtask_id,
            user_input=state.get("user_input", instruction),
            instruction=instruction,
            context_data=dict(state.get("context_data") or {}),
            previous_outputs=dict(state.get("agent_outputs") or {}),
            correlation_id=state.get("correlation_id"),
        )

        with bind_observability_context(
            workflow_id=wf_id,
            correlation_id=state.get("correlation_id"),
            agent_name="dispatcher",
        ):
            plan = await asyncio.wait_for(
                dispatcher.execute(ctx),
                timeout=self._settings.agent_timeout_seconds,
            )

        if not isinstance(plan, DispatcherPlan):
            plan = DispatcherPlan.model_validate(plan.model_dump(mode="json"))

        routes = [route.model_dump(mode="json") for route in plan.routes]
        return {
            "workflow_id": wf_id,
            "task_id": task_id,
            "comm_dispatcher_plan": plan.model_dump(mode="json"),
            "comm_routes": routes,
            "comm_status": "routed",
            "execution_history": [
                build_transition_record(
                    "comm_subgraph.dispatch_analyze",
                    status="ok",
                    detail={"channels": [r["channel"] for r in routes]},
                )
            ],
        }

    async def prepare_gmail(self, state: CommunicationSubgraphState) -> dict[str, Any]:
        """Run `GmailAgent` to compose structured email drafts."""
        gmail_agent = self._agents.get("gmail")
        if gmail_agent is None:
            return {}

        routes = [
            r for r in (state.get("comm_routes") or []) if r.get("channel") == ChannelType.GMAIL
        ]
        if not routes:
            return {}

        wf_id = str(state["workflow_id"])
        ctx = AgentExecutionContext(
            workflow_id=UUID(wf_id),
            task_id=state["task_id"],
            subtask_id="gmail",
            user_input=state.get("user_input", ""),
            instruction="; ".join(str(r.get("instruction", "")) for r in routes),
            context_data={
                **dict(state.get("context_data") or {}),
                "routes": routes,
            },
            previous_outputs=dict(state.get("agent_outputs") or {}),
            correlation_id=state.get("correlation_id"),
        )

        with bind_observability_context(
            workflow_id=wf_id,
            correlation_id=state.get("correlation_id"),
            agent_name="gmail",
        ):
            report = await asyncio.wait_for(
                gmail_agent.execute(ctx),
                timeout=self._settings.agent_timeout_seconds,
            )

        if not isinstance(report, GmailAgentReport):
            report = GmailAgentReport.model_validate(report.model_dump(mode="json"))

        drafts = [d.model_dump(mode="json") for d in report.drafts]
        return {
            "comm_gmail_drafts": drafts,
            "intermediate_messages": [
                {
                    "message_id": str(uuid4()),
                    "sender": "gmail",
                    "receiver": "dispatcher",
                    "workflow_id": wf_id,
                    "task_id": state["task_id"],
                    "message_type": "result",
                    "content": {"draft_count": len(drafts)},
                    "timestamp": utc_iso_now(),
                    "correlation_id": state.get("correlation_id"),
                }
            ],
            "execution_history": [
                build_transition_record(
                    "comm_subgraph.prepare_gmail",
                    status="ok",
                    detail={"draft_count": len(drafts)},
                )
            ],
        }

    async def prepare_whatsapp(self, state: CommunicationSubgraphState) -> dict[str, Any]:
        """Run `WhatsAppAgent` to compose structured WhatsApp drafts."""
        wa_agent = self._agents.get("whatsapp")
        if wa_agent is None:
            return {}

        routes = [
            r for r in (state.get("comm_routes") or []) if r.get("channel") == ChannelType.WHATSAPP
        ]
        if not routes:
            return {}

        wf_id = str(state["workflow_id"])
        ctx = AgentExecutionContext(
            workflow_id=UUID(wf_id),
            task_id=state["task_id"],
            subtask_id="whatsapp",
            user_input=state.get("user_input", ""),
            instruction="; ".join(str(r.get("instruction", "")) for r in routes),
            context_data={
                **dict(state.get("context_data") or {}),
                "routes": routes,
            },
            previous_outputs=dict(state.get("agent_outputs") or {}),
            correlation_id=state.get("correlation_id"),
        )

        with bind_observability_context(
            workflow_id=wf_id,
            correlation_id=state.get("correlation_id"),
            agent_name="whatsapp",
        ):
            report = await asyncio.wait_for(
                wa_agent.execute(ctx),
                timeout=self._settings.agent_timeout_seconds,
            )

        if not isinstance(report, WhatsAppAgentReport):
            report = WhatsAppAgentReport.model_validate(report.model_dump(mode="json"))

        drafts = [d.model_dump(mode="json") for d in report.drafts]
        return {
            "comm_whatsapp_drafts": drafts,
            "intermediate_messages": [
                {
                    "message_id": str(uuid4()),
                    "sender": "whatsapp",
                    "receiver": "dispatcher",
                    "workflow_id": wf_id,
                    "task_id": state["task_id"],
                    "message_type": "result",
                    "content": {"draft_count": len(drafts)},
                    "timestamp": utc_iso_now(),
                    "correlation_id": state.get("correlation_id"),
                }
            ],
            "execution_history": [
                build_transition_record(
                    "comm_subgraph.prepare_whatsapp",
                    status="ok",
                    detail={"draft_count": len(drafts)},
                )
            ],
        }

    async def aggregate_drafts(self, state: CommunicationSubgraphState) -> dict[str, Any]:
        """Collect drafted messages from Gmail and WhatsApp branches."""
        gmail_drafts = state.get("comm_gmail_drafts") or []
        wa_drafts = state.get("comm_whatsapp_drafts") or []
        return {
            "comm_status": "awaiting_approval" if (gmail_drafts or wa_drafts) else "empty",
            "execution_history": [
                build_transition_record(
                    "comm_subgraph.aggregate_drafts",
                    status="ok",
                    detail={
                        "gmail_drafts": len(gmail_drafts),
                        "whatsapp_drafts": len(wa_drafts),
                    },
                )
            ],
        }

    async def approve_dispatch(self, state: CommunicationSubgraphState) -> dict[str, Any]:
        """Pause via LangGraph interrupt for human approval before outbound sends."""
        gmail_drafts = state.get("comm_gmail_drafts") or []
        wa_drafts = state.get("comm_whatsapp_drafts") or []

        decision = interrupt(
            {
                "workflow_id": state.get("workflow_id"),
                "task_id": state.get("task_id"),
                "approval_type": "communication_dispatch",
                "reason": "Human approval required before sending Gmail/WhatsApp messages.",
                "gmail_drafts": gmail_drafts,
                "whatsapp_drafts": wa_drafts,
            }
        )

        approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
        note = decision.get("reason") if isinstance(decision, dict) else None
        return {
            "comm_approval_decision": {"approved": approved, "note": note},
            "comm_status": "approved" if approved else "rejected",
            "execution_history": [
                build_transition_record(
                    "comm_subgraph.approve_dispatch",
                    status="approved" if approved else "rejected",
                )
            ],
        }

    async def send_channels(self, state: CommunicationSubgraphState) -> dict[str, Any]:
        """Dispatch approved Gmail and WhatsApp drafts concurrently via `ToolRegistry`."""
        wf_uuid = UUID(state["workflow_id"]) if state.get("workflow_id") else None
        gmail_drafts = state.get("comm_gmail_drafts") or []
        wa_drafts = state.get("comm_whatsapp_drafts") or []

        coros: list[Any] = []
        for draft in gmail_drafts:
            coros.append(
                self._tools.execute(
                    "gmail_send",
                    {
                        "to": draft["to"],
                        "cc": draft.get("cc", []),
                        "subject": draft["subject"],
                        "body": draft["body"],
                    },
                    agent_name="gmail",
                    agent_role="gmail",
                    workflow_id=wf_uuid,
                    approved=True,
                )
            )
        for draft in wa_drafts:
            coros.append(
                self._tools.execute(
                    "whatsapp_send",
                    {
                        "to_phone": draft["to_phone"],
                        "message": draft["message"],
                        "template_name": draft.get("template_name"),
                    },
                    agent_name="whatsapp",
                    agent_role="whatsapp",
                    workflow_id=wf_uuid,
                    approved=True,
                )
            )

        results = await asyncio.gather(*coros) if coros else []
        deliveries = [res.model_dump() for res in results]
        return {
            "comm_delivery_results": deliveries,
            "tool_results": deliveries,
            "comm_status": "dispatched",
            "execution_history": [
                build_transition_record(
                    "comm_subgraph.send_channels",
                    status="ok",
                    detail={"sent_count": len(deliveries)},
                )
            ],
        }

    async def finalize_communication(self, state: CommunicationSubgraphState) -> dict[str, Any]:
        """Emit final structured communication report back into parent/subgraph state."""
        subtask = state.get("current_subtask") or {}
        subtask_id = str(subtask.get("id") or "communication_automation")
        summary_payload = {
            "subtask_id": subtask_id,
            "status": state.get("comm_status", "completed"),
            "dispatcher_plan": state.get("comm_dispatcher_plan"),
            "gmail_drafts": state.get("comm_gmail_drafts") or [],
            "whatsapp_drafts": state.get("comm_whatsapp_drafts") or [],
            "approval": state.get("comm_approval_decision"),
            "deliveries": state.get("comm_delivery_results") or [],
        }
        return {
            "agent_outputs": {subtask_id: summary_payload},
            "completed_subtasks": [subtask_id],
            "execution_history": [
                build_transition_record(
                    "comm_subgraph.finalize",
                    status=str(state.get("comm_status", "completed")),
                )
            ],
        }


def _fan_out_channels(state: CommunicationSubgraphState) -> list[Send] | str:
    routes = state.get("comm_routes") or []
    channels = {str(r.get("channel")) for r in routes}
    dispatches: list[Send] = []
    if ChannelType.GMAIL.value in channels:
        dispatches.append(Send("prepare_gmail", state))
    if ChannelType.WHATSAPP.value in channels:
        dispatches.append(Send("prepare_whatsapp", state))
    return dispatches or "aggregate_drafts"


def _route_after_aggregate(state: CommunicationSubgraphState) -> str:
    if state.get("comm_gmail_drafts") or state.get("comm_whatsapp_drafts"):
        return "approve_dispatch"
    return "finalize_communication"


def _route_after_approval(state: CommunicationSubgraphState) -> str:
    decision = state.get("comm_approval_decision") or {}
    if decision.get("approved"):
        return "send_channels"
    return "finalize_communication"


def build_communication_subgraph(
    *,
    agents: dict[str, BaseAgent],
    tool_registry: ToolRegistry,
    settings: AgentFlowSettings,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build and compile the Gmail / WhatsApp / Dispatcher LangGraph Subgraph."""
    nodes = CommunicationSubgraphNodes(
        agents=agents,
        tool_registry=tool_registry,
        settings=settings,
    )
    builder: StateGraph[CommunicationSubgraphState] = StateGraph(CommunicationSubgraphState)

    builder.add_node("dispatch_analyze", nodes.dispatch_analyze)
    builder.add_node("prepare_gmail", nodes.prepare_gmail)
    builder.add_node("prepare_whatsapp", nodes.prepare_whatsapp)
    builder.add_node("aggregate_drafts", nodes.aggregate_drafts)
    builder.add_node("approve_dispatch", nodes.approve_dispatch)
    builder.add_node("send_channels", nodes.send_channels)
    builder.add_node("finalize_communication", nodes.finalize_communication)

    builder.add_edge(START, "dispatch_analyze")
    builder.add_conditional_edges(
        "dispatch_analyze",
        _fan_out_channels,
        ["prepare_gmail", "prepare_whatsapp", "aggregate_drafts"],
    )
    builder.add_edge("prepare_gmail", "aggregate_drafts")
    builder.add_edge("prepare_whatsapp", "aggregate_drafts")
    builder.add_conditional_edges(
        "aggregate_drafts",
        _route_after_aggregate,
        {
            "approve_dispatch": "approve_dispatch",
            "finalize_communication": "finalize_communication",
        },
    )
    builder.add_conditional_edges(
        "approve_dispatch",
        _route_after_approval,
        {
            "send_channels": "send_channels",
            "finalize_communication": "finalize_communication",
        },
    )
    builder.add_edge("send_channels", "finalize_communication")
    builder.add_edge("finalize_communication", END)

    return builder.compile(checkpointer=checkpointer)

"""LangGraph StateGraph construction for AgentFlow orchestration."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agentflow.orchestration.routing import (
    fan_out_delegate_tasks,
    route_after_collect_results,
    route_after_recover,
    route_after_review,
    route_after_validate_plan,
    route_after_wait_for_human,
)
from agentflow.orchestration.state import AgentState

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

    from agentflow.config import AgentFlowSettings
    from agentflow.orchestration.nodes import OrchestrationNodes


def build_orchestration_graph(
    nodes: OrchestrationNodes,
    *,
    settings: AgentFlowSettings,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    communication_subgraph: CompiledStateGraph[Any, Any, Any, Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build and compile the multi-agent LangGraph `StateGraph`."""
    builder: StateGraph[AgentState] = StateGraph(AgentState)

    builder.add_node("observe", nodes.observe)
    builder.add_node("understand", nodes.understand)
    builder.add_node("plan", nodes.plan)
    builder.add_node("validate_plan", nodes.validate_plan)
    builder.add_node("select_agents", nodes.select_agents)
    builder.add_node("delegate_tasks", nodes.delegate_tasks)
    builder.add_node("execute_agents", nodes.execute_agents)
    if communication_subgraph is not None:
        builder.add_node("communication_subgraph", communication_subgraph)
    builder.add_node("collect_results", nodes.collect_results)
    builder.add_node("review_results", nodes.review_results)
    builder.add_node("wait_for_human", nodes.wait_for_human)
    builder.add_node("recover", nodes.recover)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "observe")
    builder.add_edge("observe", "understand")
    builder.add_edge("understand", "plan")
    builder.add_edge("plan", "validate_plan")

    builder.add_conditional_edges(
        "validate_plan",
        route_after_validate_plan,
        {
            "select_agents": "select_agents",
            "recover": "recover",
        },
    )

    builder.add_edge("select_agents", "delegate_tasks")

    delegate_targets = (
        ["execute_agents", "communication_subgraph", "collect_results"]
        if communication_subgraph is not None
        else ["execute_agents", "collect_results"]
    )
    builder.add_conditional_edges(
        "delegate_tasks",
        fan_out_delegate_tasks,
        delegate_targets,
    )

    builder.add_edge("execute_agents", "collect_results")
    if communication_subgraph is not None:
        builder.add_edge("communication_subgraph", "collect_results")

    builder.add_conditional_edges(
        "collect_results",
        route_after_collect_results,
        {
            "recover": "recover",
            "wait_for_human": "wait_for_human",
            "select_agents": "select_agents",
            "review_results": "review_results",
        },
    )

    builder.add_conditional_edges(
        "review_results",
        partial(route_after_review, settings=settings),
        {
            "finalize": "finalize",
            "plan": "plan",
            "wait_for_human": "wait_for_human",
            "recover": "recover",
        },
    )

    builder.add_conditional_edges(
        "wait_for_human",
        route_after_wait_for_human,
        {
            "select_agents": "select_agents",
            "review_results": "review_results",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "recover",
        route_after_recover,
        {
            "plan": "plan",
            "finalize": "finalize",
        },
    )

    builder.add_edge("finalize", END)

    resolved_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=resolved_checkpointer)

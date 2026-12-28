"""Pure conditional routing functions for the AgentFlow LangGraph workflow."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langgraph.types import Send

from agentflow.orchestration.state import AgentState, ApprovalStatus

if TYPE_CHECKING:
    from agentflow.config import AgentFlowSettings


def route_after_validate_plan(state: AgentState) -> str:
    """Route to agent selection when plan is valid, or recovery on validation errors."""
    if state.get("error_details") is not None:
        return "recover"
    return "select_agents"


def fan_out_delegate_tasks(state: AgentState) -> list[Send] | str:
    """Fan out ready subtasks in parallel using LangGraph `Send`.

    Routes `dispatcher` / `communication_automation` subtasks to the nested
    `communication_subgraph`, and all other subtasks to `execute_agents`.
    """
    pending = state.get("pending_subtasks") or []
    if not pending:
        return "collect_results"

    subtask_map = {str(st["id"]): st for st in (state.get("subtasks") or [])}
    dispatches: list[Send] = []
    for sid in pending:
        subtask = subtask_map.get(sid)
        if subtask is None:
            continue
        target_node = (
            "communication_subgraph"
            if str(subtask.get("assigned_agent")) in {"dispatcher", "communication_automation"}
            else "execute_agents"
        )
        dispatches.append(
            Send(
                target_node,
                {
                    **state,
                    "current_subtask": subtask,
                },
            )
        )
    return dispatches or "collect_results"


def route_after_collect_results(state: AgentState) -> str:
    """Route to recovery, human approval, next wave, or review."""
    if state.get("error_details") is not None:
        return "recover"
    if state.get("approval_status") == ApprovalStatus.PENDING.value:
        return "wait_for_human"

    completed = set(state.get("completed_subtasks") or [])
    total_subtasks = len(state.get("subtasks") or [])
    if len(completed) < total_subtasks:
        return "select_agents"
    return "review_results"


def route_after_review(state: AgentState, *, settings: AgentFlowSettings) -> str:
    """Route based on review decision, approval requirement, errors, or iteration limit."""
    if state.get("error_details") is not None:
        return "recover"

    if state.get("approval_status") == ApprovalStatus.PENDING.value:
        return "wait_for_human"

    reviews = state.get("review_results") or []
    if not reviews:
        return "finalize"

    latest = reviews[-1]
    if latest.get("approved"):
        return "finalize"

    iteration_count = int(state.get("iteration_count", 0))
    if iteration_count >= settings.max_iterations:
        return "finalize"

    return "plan"


def route_after_wait_for_human(state: AgentState) -> str:
    """Resume execution after human approval or finalize on rejection."""
    if state.get("approval_status") == ApprovalStatus.APPROVED.value:
        completed = set(state.get("completed_subtasks") or [])
        total_subtasks = len(state.get("subtasks") or [])
        if len(completed) < total_subtasks:
            return "select_agents"
        return "review_results"
    return "finalize"


def route_after_recover(state: AgentState) -> str:
    """Retry planning when recovery cleared transient error; otherwise finalize."""
    if state.get("error_details") is None:
        return "plan"
    return "finalize"

"""Unit tests for the LangGraph orchestration engine, routing, parallel waves, and HITL."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agentflow import AgentFlow, ApprovalStatus, ExecutionStatus
from agentflow.agents import AgentExecutionContext, PlannerAgent
from agentflow.config import AgentFlowSettings
from agentflow.exceptions import LLMProviderError
from agentflow.orchestration.state import create_initial_state


class _ScriptedChatModel(BaseChatModel):
    """Deterministic scripted LLM supporting failures and parallel/sequential calls."""

    responses: list[str | Exception]

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not self.responses:
            raise RuntimeError("No scripted responses remaining")
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        msg = AIMessage(
            content=nxt,
            usage_metadata={"input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.unit
def test_create_initial_state_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        create_initial_state("   ")


@pytest.mark.unit
async def test_full_parallel_wave_execution_and_approval() -> None:
    plan_json = json.dumps(
        {
            "task_id": "task_parallel",
            "goal": "Research two topics in parallel and summarize",
            "subtasks": [
                {
                    "id": "subtask_1",
                    "description": "Research LangGraph",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                    "priority": "high",
                },
                {
                    "id": "subtask_2",
                    "description": "Research PostgreSQL",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                    "priority": "high",
                },
            ],
        }
    )
    research_1 = json.dumps(
        {
            "subtask_id": "subtask_1",
            "summary": "LangGraph provides stateful graphs.",
            "key_findings": ["Supports Send fan-out"],
            "sources": [],
            "missing_information": [],
            "confidence": 0.9,
        }
    )
    research_2 = json.dumps(
        {
            "subtask_id": "subtask_2",
            "summary": "PostgreSQL provides ACID persistence.",
            "key_findings": ["Supports JSONB and row locks"],
            "sources": [],
            "missing_information": [],
            "confidence": 0.92,
        }
    )
    review_ok = json.dumps(
        {
            "approved": True,
            "score": 0.94,
            "issues": [],
            "feedback": "All requirements satisfied.",
            "requires_revision": False,
        }
    )

    model = _ScriptedChatModel(responses=[plan_json, research_1, research_2, review_ok])
    framework = AgentFlow(model=model, settings=AgentFlowSettings(_env_file=None))
    result = await framework.run("Research LangGraph and PostgreSQL")

    assert result.status == ExecutionStatus.COMPLETED
    assert set(result.agent_outputs.keys()) == {"subtask_1", "subtask_2"}
    assert result.review_results[-1]["approved"] is True
    assert result.final_response is not None
    assert result.final_response["status"] == ExecutionStatus.COMPLETED.value


@pytest.mark.unit
async def test_human_in_the_loop_interrupt_and_resume() -> None:
    plan_json = json.dumps(
        {
            "task_id": "task_dev",
            "goal": "Implement module",
            "subtasks": [
                {
                    "id": "subtask_dev",
                    "description": "Generate Python service code",
                    "assigned_agent": "developer",
                    "dependencies": [],
                    "priority": "high",
                }
            ],
        }
    )
    dev_json = json.dumps(
        {
            "subtask_id": "subtask_dev",
            "architecture_analysis": "Clean service",
            "implementation_strategy": "FastAPI router",
            "proposed_changes": ["Add route"],
            "code_artifacts": [
                {
                    "filename": "route.py",
                    "language": "python",
                    "content": "def ping(): return 'pong'",
                }
            ],
            "identified_risks": [],
            "requires_execution_approval": True,
            "recommended_actions": ["Review code"],
        }
    )
    review_ok = json.dumps(
        {
            "approved": True,
            "score": 0.9,
            "issues": [],
            "feedback": "Approved after human sign-off.",
            "requires_revision": False,
        }
    )

    model = _ScriptedChatModel(responses=[plan_json, dev_json, review_ok])
    settings = AgentFlowSettings(_env_file=None, require_approval_for_code_execution=True)
    framework = AgentFlow(model=model, settings=settings)

    paused = await framework.run("Write ping route")
    assert paused.status == ExecutionStatus.WAITING_FOR_APPROVAL
    assert paused.approval_status == ApprovalStatus.PENDING

    resumed = await framework.resume(paused.workflow_id, resume_payload={"approved": True})
    assert resumed.status == ExecutionStatus.COMPLETED
    assert resumed.approval_status == ApprovalStatus.APPROVED
    assert "subtask_dev" in resumed.agent_outputs


@pytest.mark.unit
async def test_human_rejection_cancels_workflow() -> None:
    plan_json = json.dumps(
        {
            "task_id": "task_reject",
            "goal": "Run sensitive task",
            "subtasks": [
                {
                    "id": "subtask_sensitive",
                    "description": "Dangerous step",
                    "assigned_agent": "developer",
                    "dependencies": [],
                    "requires_approval": True,
                }
            ],
        }
    )
    model = _ScriptedChatModel(responses=[plan_json])
    framework = AgentFlow(model=model, settings=AgentFlowSettings(_env_file=None))

    paused = await framework.run("Perform sensitive action")
    assert paused.status == ExecutionStatus.WAITING_FOR_APPROVAL

    rejected = await framework.resume(
        paused.workflow_id,
        resume_payload={"approved": False, "reason": "Action disallowed"},
    )
    assert rejected.status == ExecutionStatus.CANCELLED
    assert rejected.approval_status == ApprovalStatus.REJECTED


@pytest.mark.unit
async def test_review_revision_loop_and_max_iterations() -> None:
    plan_1 = json.dumps(
        {
            "task_id": "task_rev",
            "goal": "Research topic",
            "subtasks": [
                {
                    "id": "s1",
                    "description": "Initial research",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                }
            ],
        }
    )
    res_1 = json.dumps(
        {
            "subtask_id": "s1",
            "summary": "Brief initial notes",
            "key_findings": ["Note 1"],
            "sources": [],
            "missing_information": ["Depth"],
            "confidence": 0.5,
        }
    )
    review_reject = json.dumps(
        {
            "approved": False,
            "score": 0.45,
            "issues": [
                {
                    "severity": "warning",
                    "area": "completeness",
                    "description": "Needs deeper analysis",
                }
            ],
            "feedback": "Expand findings.",
            "requires_revision": True,
        }
    )
    plan_2 = json.dumps(
        {
            "task_id": "task_rev",
            "goal": "Expanded research",
            "subtasks": [
                {
                    "id": "s2",
                    "description": "Deep research",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                }
            ],
        }
    )
    res_2 = json.dumps(
        {
            "subtask_id": "s2",
            "summary": "Comprehensive analysis",
            "key_findings": ["Detail A", "Detail B"],
            "sources": [],
            "missing_information": [],
            "confidence": 0.92,
        }
    )
    review_accept = json.dumps(
        {
            "approved": True,
            "score": 0.91,
            "issues": [],
            "feedback": "Complete.",
            "requires_revision": False,
        }
    )

    model = _ScriptedChatModel(
        responses=[plan_1, res_1, review_reject, plan_2, res_2, review_accept]
    )
    framework = AgentFlow(
        model=model,
        settings=AgentFlowSettings(_env_file=None, max_iterations=3),
    )
    result = await framework.run("Deeply research topic")
    assert result.status == ExecutionStatus.COMPLETED
    assert result.iteration_count == 2
    assert len(result.review_results) == 2


@pytest.mark.unit
async def test_transient_planner_error_recovers_and_bounded_retries_stop() -> None:
    class _FlakyPlanner(PlannerAgent):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def execute(self, context: AgentExecutionContext) -> Any:
            self.calls += 1
            if self.calls == 1:
                raise LLMProviderError("Temporary 503 error", retryable=True)
            return await super().execute(context)

    plan_ok = json.dumps(
        {
            "task_id": "task_recover",
            "goal": "Recover cleanly",
            "subtasks": [
                {
                    "id": "s1",
                    "description": "Do research",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                }
            ],
        }
    )
    res_ok = json.dumps(
        {
            "subtask_id": "s1",
            "summary": "Recovered output",
            "key_findings": ["Resilient"],
            "sources": [],
            "missing_information": [],
            "confidence": 0.88,
        }
    )
    rev_ok = json.dumps(
        {
            "approved": True,
            "score": 0.88,
            "issues": [],
            "feedback": "Good.",
            "requires_revision": False,
        }
    )

    model = _ScriptedChatModel(responses=[plan_ok, res_ok, rev_ok])
    flaky_planner = _FlakyPlanner()
    flaky_planner.bind_model(model)

    framework = AgentFlow(model=model, settings=AgentFlowSettings(_env_file=None, max_retries=2))
    framework.register_agent(flaky_planner)

    result = await framework.run("Test recovery")
    assert result.status == ExecutionStatus.COMPLETED
    assert result.retry_count == 1

    # Now verify bounded retry stops on permanent failure
    always_fail = _ScriptedChatModel(
        responses=[
            RuntimeError("Network reset"),
            RuntimeError("Network reset"),
            RuntimeError("Network reset"),
        ]
    )
    # Use default PlannerAgent against ConnectionError (retryable) with max_retries=1
    conn_fail = _ScriptedChatModel(
        responses=[
            ConnectionError("down"),
            ConnectionError("still down"),
        ]
    )
    framework_fail = AgentFlow(
        model=conn_fail,
        settings=AgentFlowSettings(_env_file=None, max_retries=1),
    )
    failed = await framework_fail.run("Should fail after retry budget")
    assert failed.status == ExecutionStatus.FAILED
    assert failed.retry_count == 1
    assert failed.error_details is not None
    del always_fail

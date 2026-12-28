"""Unit tests for ExecutionEngine reliability, metrics tracking, LangSmith, and security."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agentflow import AgentFlow, ExecutionStatus
from agentflow.config import AgentFlowSettings
from agentflow.exceptions import (
    ConcurrencyConflictError,
    LLMProviderError,
    WorkflowCancelledError,
    WorkflowTimeoutError,
)
from agentflow.integrations import configure_langsmith
from agentflow.observability import MetricsRegistry
from agentflow.orchestration import ExecutionEngine


class _MetricsMockLLM(BaseChatModel):
    responses: list[str]

    @property
    def _llm_type(self) -> str:
        return "metrics-mock-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(
            content=self.responses.pop(0),
            usage_metadata={"input_tokens": 15, "output_tokens": 10, "total_tokens": 25},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.unit
async def test_execution_engine_retries_idempotency_and_concurrency_lock() -> None:
    engine = ExecutionEngine(
        task_timeout_seconds=5.0,
        max_retries=2,
        retry_base_delay_seconds=0.01,
        retry_max_delay_seconds=0.05,
    )
    attempts = 0

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise LLMProviderError("Transient 503", retryable=True)
        return "ok"

    res1 = await engine.execute_async("job-1", flaky, idempotency_key="idem-a")
    assert res1 == "ok"
    assert attempts == 2
    assert engine.get_status("job-1") == "completed"

    # Idempotency returns cached result without re-running
    res2 = await engine.execute_async("job-1", flaky, idempotency_key="idem-a")
    assert res2 == "ok"
    assert attempts == 2

    # Concurrent lock prevents duplicate execution on same key
    gate = asyncio.Event()

    async def blocker() -> str:
        await gate.wait()
        return "done"

    task1 = asyncio.create_task(engine.execute_async("shared-job", blocker))
    await asyncio.sleep(0.02)
    with pytest.raises(ConcurrencyConflictError):
        await engine.execute_async("shared-job", blocker)
    gate.set()
    assert await task1 == "done"


@pytest.mark.unit
async def test_execution_engine_timeout_and_graceful_cancel() -> None:
    engine = ExecutionEngine(task_timeout_seconds=0.05, max_retries=0)

    async def slow() -> str:
        await asyncio.sleep(0.5)
        return "late"

    with pytest.raises(WorkflowTimeoutError):
        await engine.execute_async("slow-job", slow)
    assert engine.get_status("slow-job") == "failed"

    async def cancellable() -> str:
        await asyncio.sleep(1.0)
        return "done"

    task = asyncio.create_task(
        engine.execute_async("cancel-job", cancellable, timeout_seconds=5.0)
    )
    await asyncio.sleep(0.02)
    assert await engine.cancel("cancel-job") is True
    with pytest.raises(WorkflowCancelledError):
        await task
    assert engine.get_status("cancel-job") == "cancelled"


@pytest.mark.unit
def test_sync_execution_and_metrics_snapshot() -> None:
    plan_json = json.dumps(
        {
            "task_id": "t_sync",
            "goal": "Sync run",
            "subtasks": [
                {
                    "id": "s1",
                    "description": "Research",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                }
            ],
        }
    )
    res_json = json.dumps(
        {
            "subtask_id": "s1",
            "summary": "Done",
            "key_findings": ["Fact 1"],
            "sources": [],
            "missing_information": [],
            "confidence": 0.9,
        }
    )
    rev_json = json.dumps(
        {
            "approved": True,
            "score": 0.95,
            "issues": [],
            "feedback": "Great",
            "requires_revision": False,
        }
    )
    framework = AgentFlow(
        model=_MetricsMockLLM(responses=[plan_json, res_json, rev_json]),
        settings=AgentFlowSettings(_env_file=None),
    )
    result = framework.run_sync("Run synchronously")
    assert result.status == ExecutionStatus.COMPLETED

    snap = framework.metrics.snapshot()
    assert snap.workflows_total == 1
    assert snap.workflows_completed == 1
    assert snap.workflow_completion_rate == 1.0
    assert snap.avg_review_score == 0.95
    assert snap.total_tokens == 75


@pytest.mark.unit
def test_metrics_registry_calculations_and_langsmith_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = MetricsRegistry()
    metrics.record_workflow(status="completed", duration_ms=100.0, retry_count=0)
    metrics.record_workflow(status="failed", duration_ms=200.0, retry_count=2)
    metrics.record_tool_execution(duration_ms=12.5)
    metrics.record_agent_execution(duration_ms=50.0)
    snap = metrics.snapshot()
    assert snap.workflow_completion_rate == 0.5
    assert snap.workflow_failure_rate == 0.5
    assert snap.total_retries == 2
    assert snap.avg_tool_duration_ms == 12.5

    disabled = AgentFlowSettings(_env_file=None, langsmith_enabled=False)
    assert configure_langsmith(disabled) is False

    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    enabled = AgentFlowSettings(
        _env_file=None,
        langsmith_enabled=True,
        langsmith_api_key="ls_test_key",
        langsmith_project="agentflow-ci",
    )
    assert configure_langsmith(enabled) is True
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGCHAIN_PROJECT"] == "agentflow-ci"

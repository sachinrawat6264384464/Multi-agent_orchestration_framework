"""Production telemetry and metrics tracking for AgentFlow."""

from __future__ import annotations

import threading

from pydantic import BaseModel, Field


class MetricsSnapshot(BaseModel):
    """Point-in-time aggregated observability metrics."""

    workflows_total: int = 0
    workflows_completed: int = 0
    workflows_failed: int = 0
    workflows_cancelled: int = 0
    workflow_completion_rate: float = 0.0
    workflow_failure_rate: float = 0.0
    avg_workflow_duration_ms: float = 0.0

    agent_executions_total: int = 0
    avg_agent_duration_ms: float = 0.0

    llm_calls_total: int = 0
    avg_llm_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0

    tool_executions_total: int = 0
    avg_tool_duration_ms: float = 0.0

    total_retries: int = 0
    review_scores: list[float] = Field(default_factory=list)
    avg_review_score: float = 0.0


class MetricsRegistry:
    """Thread-safe in-process metrics collector for workflows, agents, LLMs, and tools."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wf_total = 0
        self._wf_completed = 0
        self._wf_failed = 0
        self._wf_cancelled = 0
        self._wf_durations: list[float] = []
        self._agent_durations: list[float] = []
        self._llm_latencies: list[float] = []
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0
        self._tool_durations: list[float] = []
        self._retries = 0
        self._review_scores: list[float] = []

    def record_workflow(
        self,
        *,
        status: str,
        duration_ms: float,
        retry_count: int = 0,
    ) -> None:
        with self._lock:
            self._wf_total += 1
            if status == "completed":
                self._wf_completed += 1
            elif status == "failed":
                self._wf_failed += 1
            elif status == "cancelled":
                self._wf_cancelled += 1
            self._wf_durations.append(duration_ms)
            self._retries += max(0, retry_count)

    def record_agent_execution(self, *, duration_ms: float) -> None:
        with self._lock:
            self._agent_durations.append(duration_ms)

    def record_llm_call(
        self,
        *,
        latency_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        with self._lock:
            self._llm_latencies.append(latency_ms)
            self._input_tokens += max(0, input_tokens)
            self._output_tokens += max(0, output_tokens)
            self._total_tokens += max(0, total_tokens)

    def record_tool_execution(self, *, duration_ms: float) -> None:
        with self._lock:
            self._tool_durations.append(duration_ms)

    def record_review_score(self, score: float) -> None:
        with self._lock:
            self._review_scores.append(score)

    def snapshot(self) -> MetricsSnapshot:
        """Return a consistent point-in-time snapshot of all tracked metrics."""
        with self._lock:
            total = self._wf_total
            completion_rate = (self._wf_completed / total) if total > 0 else 0.0
            failure_rate = (self._wf_failed / total) if total > 0 else 0.0
            return MetricsSnapshot(
                workflows_total=total,
                workflows_completed=self._wf_completed,
                workflows_failed=self._wf_failed,
                workflows_cancelled=self._wf_cancelled,
                workflow_completion_rate=round(completion_rate, 4),
                workflow_failure_rate=round(failure_rate, 4),
                avg_workflow_duration_ms=_avg(self._wf_durations),
                agent_executions_total=len(self._agent_durations),
                avg_agent_duration_ms=_avg(self._agent_durations),
                llm_calls_total=len(self._llm_latencies),
                avg_llm_latency_ms=_avg(self._llm_latencies),
                total_input_tokens=self._input_tokens,
                total_output_tokens=self._output_tokens,
                total_tokens=self._total_tokens,
                tool_executions_total=len(self._tool_durations),
                avg_tool_duration_ms=_avg(self._tool_durations),
                total_retries=self._retries,
                review_scores=list(self._review_scores),
                avg_review_score=_avg(self._review_scores),
            )


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0

"""Validated Pydantic schemas for all specialized AgentFlow agents."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class Priority(StrEnum):
    """Task and subtask priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Complexity(StrEnum):
    """Estimated task complexity."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SubtaskSpec(BaseModel):
    """Single unit of work assigned to a specialized agent."""

    id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1)
    assigned_agent: str = Field(min_length=1, max_length=64)
    dependencies: list[str] = Field(default_factory=list)
    priority: Priority = Priority.MEDIUM
    required_tools: list[str] = Field(default_factory=list)
    requires_approval: bool = False


class ExecutionPlan(BaseModel):
    """Validated DAG execution plan emitted by the PlannerAgent."""

    task_id: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    intent: str = Field(default="general_task", min_length=1)
    complexity: Complexity = Complexity.MEDIUM
    subtasks: list[SubtaskSpec] = Field(min_length=1)
    parallel_groups: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_dag(self) -> ExecutionPlan:
        ids = [subtask.id for subtask in self.subtasks]
        if len(ids) != len(set(ids)):
            raise ValueError("ExecutionPlan contains duplicate subtask IDs")

        known = set(ids)
        in_degree: dict[str, int] = dict.fromkeys(ids, 0)
        dependents: dict[str, list[str]] = {sid: [] for sid in ids}

        for subtask in self.subtasks:
            for dep in subtask.dependencies:
                if dep == subtask.id:
                    raise ValueError(f"Subtask '{subtask.id}' cannot depend on itself")
                if dep not in known:
                    raise ValueError(
                        f"Subtask '{subtask.id}' references unknown dependency '{dep}'"
                    )
                in_degree[subtask.id] += 1
                dependents[dep].append(subtask.id)

        # Kahn's topological sort to guarantee acyclic DAG
        queue = [sid for sid, deg in in_degree.items() if deg == 0]
        visited = 0
        while queue:
            current = queue.pop(0)
            visited += 1
            for nxt in dependents[current]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if visited != len(ids):
            raise ValueError("ExecutionPlan contains a dependency cycle")

        if not self.parallel_groups:
            self.parallel_groups = self.compute_execution_waves()
        return self

    def compute_execution_waves(self) -> list[list[str]]:
        """Group subtasks into topological execution waves for parallel execution."""
        remaining = {subtask.id: set(subtask.dependencies) for subtask in self.subtasks}
        waves: list[list[str]] = []
        while remaining:
            ready = sorted(sid for sid, deps in remaining.items() if not deps)
            if not ready:
                raise ValueError("Cycle detected while computing execution waves")
            waves.append(ready)
            for sid in ready:
                remaining.pop(sid)
            for deps in remaining.values():
                deps.difference_update(ready)
        return waves


class ResearchSource(BaseModel):
    """Evidence source referenced by the ResearcherAgent."""

    title: str = Field(min_length=1)
    source_ref: str = Field(min_length=1)
    excerpt: str = ""
    verified: bool = False


class ResearchReport(BaseModel):
    """Structured output returned by the ResearcherAgent."""

    subtask_id: str = Field(default="research")
    summary: str = Field(min_length=1)
    key_findings: list[str] = Field(default_factory=list)
    sources: list[ResearchSource] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class CodeArtifact(BaseModel):
    """Proposed code or configuration artifact produced by the DeveloperAgent."""

    filename: str = Field(min_length=1)
    language: str = Field(default="python", min_length=1)
    content: str = Field(min_length=1)
    description: str = ""


class DevelopmentReport(BaseModel):
    """Structured output returned by the DeveloperAgent."""

    subtask_id: str = Field(default="development")
    architecture_analysis: str = Field(min_length=1)
    implementation_strategy: str = Field(min_length=1)
    proposed_changes: list[str] = Field(default_factory=list)
    code_artifacts: list[CodeArtifact] = Field(default_factory=list)
    identified_risks: list[str] = Field(default_factory=list)
    requires_execution_approval: bool = True
    recommended_actions: list[str] = Field(default_factory=list)


class ReviewSeverity(StrEnum):
    """Severity of issues detected during review."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class ReviewIssue(BaseModel):
    """Specific issue identified by the ReviewerAgent."""

    severity: ReviewSeverity = ReviewSeverity.WARNING
    area: str = Field(min_length=1)
    description: str = Field(min_length=1)
    suggestion: str = ""


class EvaluationCriteria(BaseModel):
    """Configurable evaluation thresholds for the ReviewerAgent."""

    min_approval_score: float = Field(default=0.75, ge=0.0, le=1.0)
    require_sources_for_research: bool = False
    require_no_critical_issues: bool = True
    criteria_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "completeness": 0.35,
            "accuracy": 0.30,
            "consistency": 0.20,
            "safety": 0.15,
        }
    )


class ReviewResult(BaseModel):
    """Structured evaluation returned by the ReviewerAgent."""

    approved: bool
    score: float = Field(ge=0.0, le=1.0)
    issues: list[ReviewIssue] = Field(default_factory=list)
    feedback: str = Field(min_length=1)
    requires_revision: bool
    criteria_scores: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_consistency(self) -> ReviewResult:
        if self.approved and self.requires_revision:
            raise ValueError("ReviewResult cannot be both approved and require revision")
        return self


class ChannelType(StrEnum):
    """Supported automated communication channels."""

    GMAIL = "gmail"
    WHATSAPP = "whatsapp"


class EmailDraft(BaseModel):
    """Structured email draft prepared by `GmailAgent`."""

    to: list[str] = Field(min_length=1)
    cc: list[str] = Field(default_factory=list)
    subject: str = Field(min_length=1, max_length=256)
    body: str = Field(min_length=1, max_length=32_000)
    rationale: str = ""


class GmailAgentReport(BaseModel):
    """Structured output returned by `GmailAgent` before approved dispatch."""

    subtask_id: str = Field(default="gmail")
    drafts: list[EmailDraft] = Field(default_factory=list)
    summary: str = Field(min_length=1)
    requires_approval: bool = True


class WhatsAppDraft(BaseModel):
    """Structured WhatsApp message draft prepared by `WhatsAppAgent`."""

    to_phone: str = Field(min_length=5, max_length=32)
    message: str = Field(min_length=1, max_length=4096)
    template_name: str | None = Field(default=None, max_length=128)
    rationale: str = ""


class WhatsAppAgentReport(BaseModel):
    """Structured output returned by `WhatsAppAgent` before approved dispatch."""

    subtask_id: str = Field(default="whatsapp")
    drafts: list[WhatsAppDraft] = Field(default_factory=list)
    summary: str = Field(min_length=1)
    requires_approval: bool = True


class DispatchRoute(BaseModel):
    """Single channel routing directive produced by `AutomationDispatcherAgent`."""

    channel: ChannelType
    target: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    priority: Priority = Priority.MEDIUM
    requires_approval: bool = True


class DispatcherPlan(BaseModel):
    """Multi-channel routing plan produced by `AutomationDispatcherAgent`."""

    subtask_id: str = Field(default="dispatcher")
    routes: list[DispatchRoute] = Field(min_length=1)
    parallel_dispatch: bool = True
    summary: str = Field(min_length=1)

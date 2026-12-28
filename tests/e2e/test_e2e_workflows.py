"""End-to-end tests exercising multi-agent orchestration, DB persistence, tools, and resume."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel

from agentflow import AgentFlow, ExecutionStatus
from agentflow.agents import AgentExecutionContext, AgentRole, BaseAgent
from agentflow.config import AgentFlowSettings
from agentflow.database import DatabaseCheckpointer, DatabaseManager
from agentflow.tools import SearchHit, StaticSearchBackend, WebSearchTool

if TYPE_CHECKING:
    from pathlib import Path


class _E2EMockLLM(BaseChatModel):
    responses: list[str]

    @property
    def _llm_type(self) -> str:
        return "e2e-mock-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(
            content=self.responses.pop(0),
            usage_metadata={"input_tokens": 30, "output_tokens": 20, "total_tokens": 50},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


class _SummaryOutput(BaseModel):
    executive_summary: str


class _ExecutiveSummarizerAgent(BaseAgent):
    name = "summarizer"
    role = AgentRole.CUSTOM
    description = "Custom agent summarizing multi-agent deliverables."
    allowed_tools = ()

    async def execute(self, context: AgentExecutionContext) -> BaseModel:
        return _SummaryOutput(
            executive_summary=f"Synthesized {len(context.previous_outputs)} prior outputs."
        )


@pytest.mark.e2e
async def test_e2e_multi_agent_pipeline_with_dependencies_tools_and_custom_agent(
    tmp_path: Path,
) -> None:
    db = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'e2e.db'}")
    await db.create_schema()

    plan_json = json.dumps(
        {
            "task_id": "e2e_001",
            "goal": "Research LangGraph, design integration, and summarize",
            "subtasks": [
                {
                    "id": "research_step",
                    "description": "Search LangGraph persistence features",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                    "priority": "high",
                },
                {
                    "id": "dev_step",
                    "description": "Design PostgreSQL checkpointer integration",
                    "assigned_agent": "developer",
                    "dependencies": ["research_step"],
                    "priority": "high",
                },
                {
                    "id": "summary_step",
                    "description": "Produce executive summary",
                    "assigned_agent": "summarizer",
                    "dependencies": ["dev_step"],
                    "priority": "low",
                },
            ],
        }
    )
    research_json = json.dumps(
        {
            "subtask_id": "research_step",
            "summary": "LangGraph supports checkpointing via BaseCheckpointSaver.",
            "key_findings": ["Supports thread_id persistence and interrupt/resume"],
            "sources": [
                {
                    "title": "LangGraph Checkpointing",
                    "source_ref": "https://docs.langchain.example/checkpointer",
                    "verified": True,
                }
            ],
            "missing_information": [],
            "confidence": 0.94,
        }
    )
    dev_json = json.dumps(
        {
            "subtask_id": "dev_step",
            "architecture_analysis": "Use SQLAlchemy async engine with JSONB.",
            "implementation_strategy": "Implement DatabaseCheckpointer",
            "proposed_changes": ["Add workflow_checkpoints table"],
            "code_artifacts": [],
            "identified_risks": [],
            "requires_execution_approval": False,
            "recommended_actions": [],
        }
    )
    review_reject = json.dumps(
        {
            "approved": False,
            "score": 0.6,
            "issues": [
                {
                    "severity": "warning",
                    "area": "completeness",
                    "description": "Need stronger summary",
                }
            ],
            "feedback": "Refine plan once.",
            "requires_revision": True,
        }
    )
    plan_2_json = json.dumps(
        {
            "task_id": "e2e_001",
            "goal": "Finalize executive summary",
            "subtasks": [
                {
                    "id": "summary_step_2",
                    "description": "Finalize summary",
                    "assigned_agent": "summarizer",
                    "dependencies": [],
                }
            ],
        }
    )
    review_accept = json.dumps(
        {
            "approved": True,
            "score": 0.96,
            "issues": [],
            "feedback": "All deliverables verified.",
            "requires_revision": False,
        }
    )

    settings = AgentFlowSettings(_env_file=None, require_approval_for_code_execution=False)
    framework = AgentFlow(
        model=_E2EMockLLM(
            responses=[
                plan_json,
                research_json,
                dev_json,
                review_reject,
                plan_2_json,
                review_accept,
            ]
        ),
        settings=settings,
        checkpointer=DatabaseCheckpointer(db),
    )
    framework.register_agent(_ExecutiveSummarizerAgent())
    framework.register_tool(
        WebSearchTool(
            backend=StaticSearchBackend(
                [
                    SearchHit(
                        title="LangGraph Checkpointing",
                        url="https://docs.langchain.example/checkpointer",
                        snippet="Durable persistence",
                    )
                ]
            )
        ),
        overwrite=True,
    )

    try:
        result = await framework.run(
            "Research LangGraph checkpointing and design integration",
            context_data={
                "tool_requests": [
                    {"tool_name": "web_search", "arguments": {"query": "LangGraph"}}
                ]
            },
        )
        assert result.status == ExecutionStatus.COMPLETED
        assert result.iteration_count == 2
        assert "research_step" in result.agent_outputs
        assert "dev_step" in result.agent_outputs
        assert "summary_step_2" in result.agent_outputs
        assert result.review_results[-1]["approved"] is True
        assert framework.metrics.snapshot().workflows_completed == 1
    finally:
        await db.close()

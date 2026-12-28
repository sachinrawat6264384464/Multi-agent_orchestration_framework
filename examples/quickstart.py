"""Runnable AgentFlow quick-start example.

Uses an environment-configured provider if OPENAI_API_KEY is set, or falls back to
a deterministic local demo model so the example runs offline with zero API keys.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agentflow import AgentFlow
from agentflow.config import AgentFlowSettings


class DemoOfflineModel(BaseChatModel):
    """Deterministic LangChain model double for local offline demonstrations."""

    responses: list[str]

    @property
    def _llm_type(self) -> str:
        return "demo-offline"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(content=self.responses.pop(0))
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _build_demo_model() -> BaseChatModel:
    return DemoOfflineModel(
        responses=[
            json.dumps(
                {
                    "task_id": "demo_001",
                    "goal": "Research LangGraph and summarize architecture",
                    "subtasks": [
                        {
                            "id": "subtask_1",
                            "description": "Research LangGraph checkpointing",
                            "assigned_agent": "researcher",
                            "dependencies": [],
                            "priority": "high",
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "subtask_id": "subtask_1",
                    "summary": "LangGraph models multi-agent workflows as typed StateGraphs.",
                    "key_findings": [
                        "Supports conditional edges and parallel Send execution",
                        "Supports durable checkpointing and interrupt/resume",
                    ],
                    "sources": [],
                    "missing_information": [],
                    "confidence": 0.92,
                }
            ),
            json.dumps(
                {
                    "approved": True,
                    "score": 0.93,
                    "issues": [],
                    "feedback": "Task requirements satisfied.",
                    "requires_revision": False,
                }
            ),
        ]
    )


async def main() -> None:
    if os.getenv("OPENAI_API_KEY"):
        framework = AgentFlow(model_provider="openai", model_name="gpt-4o-mini")
    else:
        framework = AgentFlow(
            model=_build_demo_model(),
            settings=AgentFlowSettings(_env_file=None),
        )

    result = await framework.run("Research LangGraph and prepare a technical summary")
    print(json.dumps(result.model_dump(), indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())

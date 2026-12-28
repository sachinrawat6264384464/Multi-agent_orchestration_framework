"""Runnable example demonstrating Gmail, WhatsApp, and Dispatcher in a LangGraph Subgraph."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agentflow import AgentFlow, ExecutionStatus
from agentflow.config import AgentFlowSettings


class _DemoCommunicationLLM(BaseChatModel):
    responses: list[str]

    @property
    def _llm_type(self) -> str:
        return "demo-comm-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(content=self.responses.pop(0))
        return ChatResult(generations=[ChatGeneration(message=msg)])


async def main() -> None:
    model = _DemoCommunicationLLM(
        responses=[
            json.dumps(
                {
                    "task_id": "comm_demo_001",
                    "goal": "Notify customer on Gmail and WhatsApp",
                    "subtasks": [
                        {
                            "id": "dispatch_comm",
                            "description": "Coordinate Gmail and WhatsApp notification",
                            "assigned_agent": "communication_automation",
                            "dependencies": [],
                            "priority": "high",
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "subtask_id": "dispatch_comm",
                    "routes": [
                        {
                            "channel": "gmail",
                            "target": "customer@example.com",
                            "instruction": "Draft order confirmation email",
                        },
                        {
                            "channel": "whatsapp",
                            "target": "+15551234567",
                            "instruction": "Draft order confirmation WhatsApp update",
                        },
                    ],
                    "parallel_dispatch": True,
                    "summary": "Sending confirmation via Gmail and WhatsApp.",
                }
            ),
            json.dumps(
                {
                    "subtask_id": "gmail",
                    "drafts": [
                        {
                            "to": ["customer@example.com"],
                            "subject": "Order Confirmed",
                            "body": "Your order #1042 has been confirmed.",
                        }
                    ],
                    "summary": "Email drafted.",
                    "requires_approval": True,
                }
            ),
            json.dumps(
                {
                    "subtask_id": "whatsapp",
                    "drafts": [
                        {
                            "to_phone": "+15551234567",
                            "message": "Hi! Your order #1042 is confirmed.",
                        }
                    ],
                    "summary": "WhatsApp drafted.",
                    "requires_approval": True,
                }
            ),
            json.dumps(
                {
                    "approved": True,
                    "score": 0.95,
                    "issues": [],
                    "feedback": "Approved and dispatched safely.",
                    "requires_revision": False,
                }
            ),
        ]
    )

    framework = AgentFlow(model=model, settings=AgentFlowSettings(_env_file=None))
    paused = await framework.run("Send order #1042 confirmation on Gmail and WhatsApp")
    print("Step 1 (before approval):", paused.status)

    if paused.status == ExecutionStatus.WAITING_FOR_APPROVAL:
        completed = await framework.resume(
            paused.workflow_id,
            resume_payload={"approved": True},
        )
        print("Step 2 (after approval):", json.dumps(completed.model_dump(), indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())

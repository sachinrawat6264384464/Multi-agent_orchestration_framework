"""Unit tests for GmailAgent, WhatsAppAgent, AutomationDispatcherAgent, and subgraph."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agentflow import AgentFlow, ExecutionStatus
from agentflow.agents import (
    AutomationDispatcherAgent,
    GmailAgent,
    WhatsAppAgent,
)
from agentflow.config import AgentFlowSettings
from agentflow.exceptions import ApprovalRequiredError
from agentflow.orchestration import build_communication_subgraph
from agentflow.tools import GmailTool, ToolRegistry, WhatsAppTool


class _FakeGmailBackend:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_email(
        self,
        *,
        to: list[str],
        subject: str,
        body: str,
        cc: list[str] | None = None,
    ) -> dict[str, Any]:
        payload = {"to": to, "subject": subject, "body": body, "cc": cc or []}
        self.sent.append(payload)
        return {"delivered": True, "mode": "fake_smtp", **payload}


class _FakeWhatsAppBackend:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_message(
        self,
        *,
        to_phone: str,
        message: str,
        template_name: str | None = None,
    ) -> dict[str, Any]:
        payload = {"to_phone": to_phone, "message": message, "template_name": template_name}
        self.sent.append(payload)
        return {
            "delivered": True,
            "mode": "fake_cloud_api",
            "provider_message_id": "wamid.123",
            **payload,
        }


class _ChannelMockLLM(BaseChatModel):
    responses: list[str]

    @property
    def _llm_type(self) -> str:
        return "channel-mock-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(content=self.responses.pop(0))
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.unit
async def test_gmail_and_whatsapp_tools_require_approval() -> None:
    gmail_backend = _FakeGmailBackend()
    wa_backend = _FakeWhatsAppBackend()
    registry = ToolRegistry()
    registry.register(GmailTool(backend=gmail_backend))
    registry.register(WhatsAppTool(backend=wa_backend))

    with pytest.raises(ApprovalRequiredError):
        await registry.execute(
            "gmail_send",
            {"to": ["team@example.com"], "subject": "Update", "body": "Ready"},
            agent_name="gmail",
            agent_role="gmail",
            approved=False,
        )

    with pytest.raises(ApprovalRequiredError):
        await registry.execute(
            "whatsapp_send",
            {"to_phone": "+15551234567", "message": "Release ready"},
            agent_name="whatsapp",
            agent_role="whatsapp",
            approved=False,
        )

    res_email = await registry.execute(
        "gmail_send",
        {"to": ["team@example.com"], "subject": "Update", "body": "Ready"},
        agent_name="gmail",
        agent_role="gmail",
        approved=True,
    )
    res_wa = await registry.execute(
        "whatsapp_send",
        {"to_phone": "+15551234567", "message": "Release ready"},
        agent_name="whatsapp",
        agent_role="whatsapp",
        approved=True,
    )
    assert res_email.output["delivered"] is True
    assert res_wa.output["delivered"] is True
    assert len(gmail_backend.sent) == 1
    assert len(wa_backend.sent) == 1


@pytest.mark.unit
async def test_standalone_communication_subgraph_parallel_draft_approve_and_reject() -> None:
    dispatcher_json = json.dumps(
        {
            "subtask_id": "dispatcher",
            "routes": [
                {
                    "channel": "gmail",
                    "target": "lead@example.com",
                    "instruction": "Draft launch email",
                    "priority": "high",
                    "requires_approval": True,
                },
                {
                    "channel": "whatsapp",
                    "target": "+15550001111",
                    "instruction": "Draft launch WhatsApp alert",
                    "priority": "high",
                    "requires_approval": True,
                },
            ],
            "parallel_dispatch": True,
            "summary": "Notify via Gmail and WhatsApp in parallel.",
        }
    )
    gmail_json = json.dumps(
        {
            "subtask_id": "gmail",
            "drafts": [
                {
                    "to": ["lead@example.com"],
                    "subject": "AgentFlow v0.1 Launch",
                    "body": "The release is live.",
                }
            ],
            "summary": "Email drafted.",
            "requires_approval": True,
        }
    )
    wa_json = json.dumps(
        {
            "subtask_id": "whatsapp",
            "drafts": [
                {
                    "to_phone": "+15550001111",
                    "message": "AgentFlow v0.1 is live!",
                }
            ],
            "summary": "WhatsApp drafted.",
            "requires_approval": True,
        }
    )

    # First run: approved -> sends both channels
    gmail_backend = _FakeGmailBackend()
    wa_backend = _FakeWhatsAppBackend()
    registry = ToolRegistry()
    registry.register(GmailTool(backend=gmail_backend))
    registry.register(WhatsAppTool(backend=wa_backend))

    model_ok = _ChannelMockLLM(responses=[dispatcher_json, gmail_json, wa_json])
    agents = {
        "dispatcher": AutomationDispatcherAgent(model=model_ok),
        "gmail": GmailAgent(model=model_ok),
        "whatsapp": WhatsAppAgent(model=model_ok),
    }
    subgraph = build_communication_subgraph(
        agents=agents,
        tool_registry=registry,
        settings=AgentFlowSettings(_env_file=None),
        checkpointer=InMemorySaver(),
    )

    cfg = {"configurable": {"thread_id": "comm-1"}}
    paused = await subgraph.ainvoke(
        {
            "workflow_id": str(uuid4()),
            "task_id": "task_comm_1",
            "user_input": "Send release notification on Gmail and WhatsApp",
        },
        config=cfg,  # type: ignore[arg-type]
    )
    assert "__interrupt__" in paused

    resumed = await subgraph.ainvoke(
        Command(resume={"approved": True}),
        config=cfg,  # type: ignore[arg-type]
    )
    assert resumed["comm_status"] == "dispatched"
    assert len(gmail_backend.sent) == 1
    assert len(wa_backend.sent) == 1

    # Second run: rejected -> zero messages sent
    gmail_backend_2 = _FakeGmailBackend()
    wa_backend_2 = _FakeWhatsAppBackend()
    registry_2 = ToolRegistry()
    registry_2.register(GmailTool(backend=gmail_backend_2))
    registry_2.register(WhatsAppTool(backend=wa_backend_2))
    model_rej = _ChannelMockLLM(responses=[dispatcher_json, gmail_json, wa_json])
    agents_2 = {
        "dispatcher": AutomationDispatcherAgent(model=model_rej),
        "gmail": GmailAgent(model=model_rej),
        "whatsapp": WhatsAppAgent(model=model_rej),
    }
    subgraph_2 = build_communication_subgraph(
        agents=agents_2,
        tool_registry=registry_2,
        settings=AgentFlowSettings(_env_file=None),
        checkpointer=InMemorySaver(),
    )
    cfg_2 = {"configurable": {"thread_id": "comm-2"}}
    await subgraph_2.ainvoke(
        {
            "workflow_id": str(uuid4()),
            "task_id": "task_comm_2",
            "user_input": "Notify team",
        },
        config=cfg_2,  # type: ignore[arg-type]
    )
    rejected = await subgraph_2.ainvoke(
        Command(resume={"approved": False, "reason": "Hold off"}),
        config=cfg_2,  # type: ignore[arg-type]
    )
    assert rejected["comm_status"] == "rejected"
    assert gmail_backend_2.sent == []
    assert wa_backend_2.sent == []


@pytest.mark.unit
async def test_nested_communication_subgraph_inside_parent_agentflow() -> None:
    plan_json = json.dumps(
        {
            "task_id": "task_nested_comm",
            "goal": "Automate Gmail and WhatsApp notifications",
            "subtasks": [
                {
                    "id": "notify_step",
                    "description": "Dispatch email and WhatsApp notifications",
                    "assigned_agent": "communication_automation",
                    "dependencies": [],
                    "priority": "high",
                }
            ],
        }
    )
    dispatcher_json = json.dumps(
        {
            "subtask_id": "notify_step",
            "routes": [
                {
                    "channel": "gmail",
                    "target": "ops@example.com",
                    "instruction": "Send status email",
                },
                {
                    "channel": "whatsapp",
                    "target": "+15559990000",
                    "instruction": "Send status WhatsApp message",
                },
            ],
            "parallel_dispatch": True,
            "summary": "Dual channel route.",
        }
    )
    gmail_json = json.dumps(
        {
            "subtask_id": "gmail",
            "drafts": [
                {
                    "to": ["ops@example.com"],
                    "subject": "System Healthy",
                    "body": "All checks passed.",
                }
            ],
            "summary": "Drafted ops email.",
            "requires_approval": True,
        }
    )
    wa_json = json.dumps(
        {
            "subtask_id": "whatsapp",
            "drafts": [
                {
                    "to_phone": "+15559990000",
                    "message": "System Healthy: all checks passed.",
                }
            ],
            "summary": "Drafted ops WhatsApp.",
            "requires_approval": True,
        }
    )
    review_json = json.dumps(
        {
            "approved": True,
            "score": 0.96,
            "issues": [],
            "feedback": "Multi-channel automation completed safely.",
            "requires_revision": False,
        }
    )

    gmail_backend = _FakeGmailBackend()
    wa_backend = _FakeWhatsAppBackend()

    model = _ChannelMockLLM(
        responses=[plan_json, dispatcher_json, gmail_json, wa_json, review_json]
    )
    framework = AgentFlow(model=model, settings=AgentFlowSettings(_env_file=None))
    framework.register_tool(GmailTool(backend=gmail_backend), overwrite=True)
    framework.register_tool(WhatsAppTool(backend=wa_backend), overwrite=True)

    paused = await framework.run("Send system health updates via Gmail and WhatsApp")
    assert paused.status == ExecutionStatus.WAITING_FOR_APPROVAL

    resumed = await framework.resume(paused.workflow_id, resume_payload={"approved": True})
    assert resumed.status == ExecutionStatus.COMPLETED
    assert "notify_step" in resumed.agent_outputs
    assert resumed.agent_outputs["notify_step"]["status"] == "dispatched"
    assert len(gmail_backend.sent) == 1
    assert len(wa_backend.sent) == 1

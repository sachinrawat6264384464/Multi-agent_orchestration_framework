"""Unit tests for Phase 1 base interfaces (agents, tools, memory)."""

from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import BaseModel

from agentflow.agents import AgentExecutionContext, AgentRole, BaseAgent
from agentflow.memory import MemoryRecord, MemoryScope, MemoryStore
from agentflow.tools import BaseTool, ToolInvocationResult


class _DummyOutput(BaseModel):
    summary: str


class _DummyAgent(BaseAgent):
    name = "dummy_agent"
    role = AgentRole.CUSTOM
    description = "Dummy test agent"
    allowed_tools = ("calculator",)

    async def execute(self, context: AgentExecutionContext) -> BaseModel:
        return _DummyOutput(summary=f"Processed: {context.instruction}")


class _EchoInput(BaseModel):
    text: str


class _EchoOutput(BaseModel):
    echoed: str


class _EchoTool(BaseTool[_EchoInput, _EchoOutput]):
    name = "echo"
    description = "Echoes input text"
    input_schema = _EchoInput
    output_schema = _EchoOutput
    allowed_roles = ("researcher",)

    async def run(self, validated_input: _EchoInput) -> _EchoOutput:
        return _EchoOutput(echoed=validated_input.text)


@pytest.mark.unit
async def test_base_agent_descriptor_and_execute() -> None:
    agent = _DummyAgent()
    desc = agent.descriptor()
    assert desc.name == "dummy_agent"
    assert desc.role == AgentRole.CUSTOM
    assert desc.allowed_tools == ["calculator"]

    ctx = AgentExecutionContext(
        workflow_id=uuid4(),
        task_id="task-1",
        user_input="hello",
        instruction="summarize",
    )
    result = await agent.execute(ctx)
    assert isinstance(result, _DummyOutput)
    assert result.summary == "Processed: summarize"


@pytest.mark.unit
async def test_base_tool_validation_and_run() -> None:
    tool = _EchoTool()
    meta = tool.metadata()
    assert meta.name == "echo"
    assert meta.allowed_roles == ["researcher"]

    validated_in = tool.validate_input({"text": "agentflow"})
    out = await tool.run(validated_in)
    validated_out = tool.validate_output(out)
    assert validated_out.echoed == "agentflow"

    envelope = ToolInvocationResult(
        tool_name=tool.name,
        success=True,
        output=validated_out.model_dump(),
    )
    assert envelope.success is True


@pytest.mark.unit
def test_memory_record_and_store_abstract() -> None:
    record = MemoryRecord(
        scope=MemoryScope.AGENT,
        namespace="planner_memory",
        key="last_plan",
        value={"steps": 2},
    )
    assert record.scope == MemoryScope.AGENT
    assert record.namespace == "planner_memory"
    assert issubclass(MemoryStore, object)

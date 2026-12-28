"""Integration tests for DB-backed memory, tool audit logs, and agent communication."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from sqlalchemy import select

from agentflow.communication import CommunicationManager, MessageType
from agentflow.database import DatabaseManager, WorkflowRepository
from agentflow.database.models import ToolExecutionModel
from agentflow.memory import MemoryManager
from agentflow.tools import CalculatorTool, ToolRegistry

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.integration
async def test_postgres_memory_store_communication_and_tool_audit(tmp_path: Path) -> None:
    db = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'mem_tools.db'}")
    await db.create_schema()

    try:
        wf_id = uuid4()
        async with db.session() as session:
            await WorkflowRepository(session).create(
                workflow_id=wf_id,
                task_id="task_mt",
                user_input="Memory and tools integration",
            )

        mm = MemoryManager.with_postgres(db)
        await mm.short_term.set(wf_id, "ctx", {"step": 1, "password": "secret"})
        await mm.agent.set("researcher", "findings", {"count": 3}, workflow_id=wf_id)
        await mm.long_term.remember("knowledge", "pattern", {"use": "LangGraph"})

        loaded_st = await mm.short_term.get(wf_id, "ctx")
        assert loaded_st == {"step": 1, "password": "***REDACTED***"}
        assert await mm.long_term.recall("knowledge", "pattern") == {"use": "LangGraph"}
        agent_mem, _ = await mm.build_agent_memory_snapshot(
            agent_name="researcher",
            workflow_id=wf_id,
        )
        assert agent_mem == {"findings": {"count": 3}}

        comms = CommunicationManager(db_manager=db)
        await comms.send(
            sender_agent="researcher",
            receiver_agent="reviewer",
            workflow_id=wf_id,
            task_id="task_mt",
            message_type=MessageType.RESULT,
            content={"summary": "Done"},
        )
        messages = await comms.get_history(wf_id)
        assert len(messages) == 1
        assert messages[0].sender_agent == "researcher"

        registry = ToolRegistry(db_manager=db)
        registry.register(CalculatorTool())
        res = await registry.execute(
            "calculator",
            {"expression": "2 + 2"},
            agent_name="developer",
            agent_role="developer",
            workflow_id=wf_id,
        )
        assert res.output["result"] == 4.0

        async with db.session() as session:
            rows = (
                await session.execute(
                    select(ToolExecutionModel).where(ToolExecutionModel.workflow_id == wf_id)
                )
            ).scalars().all()
            assert len(rows) == 1
            assert rows[0].tool_name == "calculator"
            assert rows[0].status == "success"
    finally:
        await db.close()

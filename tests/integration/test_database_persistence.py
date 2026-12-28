"""Integration tests for SQLAlchemy persistence, repositories, and checkpoint recovery."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agentflow import AgentFlow, ApprovalStatus, ExecutionStatus
from agentflow.config import AgentFlowSettings
from agentflow.database import (
    ApprovalRepository,
    DatabaseCheckpointer,
    DatabaseManager,
    ExecutionLogRepository,
    TaskRepository,
    WorkflowRepository,
)
from agentflow.exceptions import ConcurrencyConflictError

if TYPE_CHECKING:
    from pathlib import Path


class _PersistentStubLLM(BaseChatModel):
    responses: list[str]

    @property
    def _llm_type(self) -> str:
        return "persistent-stub"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(content=self.responses.pop(0))
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.integration
async def test_repositories_crud_locks_and_events(tmp_path: Path) -> None:
    db_file = tmp_path / "test_agentflow.db"
    db = DatabaseManager(f"sqlite+aiosqlite:///{db_file}")
    await db.create_schema()

    try:
        assert await db.ping() is True
        wf_id = uuid4()

        async with db.session() as session:
            wf_repo = WorkflowRepository(session)
            wf = await wf_repo.create(
                workflow_id=wf_id,
                task_id="task_repo_1",
                user_input="Build persistent backend",
                idempotency_key="idem-123",
            )
            assert wf.id == wf_id

            # Idempotency lookup
            same_wf = await wf_repo.get_by_idempotency_key("idem-123")
            assert same_wf is not None and same_wf.id == wf_id

            # Concurrency lock prevents double acquisition
            locked = await wf_repo.acquire_execution_lock(workflow_id=wf_id, worker_id="worker-a")
            assert locked.status == "running"
            with pytest.raises(ConcurrencyConflictError):
                await wf_repo.acquire_execution_lock(workflow_id=wf_id, worker_id="worker-b")

            task_repo = TaskRepository(session)
            await task_repo.create_task_with_subtasks(
                workflow_id=wf_id,
                external_task_id="task_repo_1",
                goal="Persist tasks",
                intent="persistence",
                complexity="medium",
                subtasks=[
                    {
                        "id": "s1",
                        "description": "Research",
                        "assigned_agent": "researcher",
                        "dependencies": [],
                        "priority": "high",
                    }
                ],
            )

            log_repo = ExecutionLogRepository(session)
            await log_repo.record_event(
                workflow_id=wf_id,
                event_type="workflow.started",
                status="running",
                node_name="observe",
            )
            events = await log_repo.list_events(wf_id)
            assert len(events) == 1

            approval_repo = ApprovalRepository(session)
            req = await approval_repo.create(
                workflow_id=wf_id,
                requested_by_agent="developer",
                reason="Code approval",
                subtask_key="s1",
            )
            resolved = await approval_repo.resolve(
                approval_id=req.id,
                approved=True,
                decision_note="Looks good",
            )
            assert resolved.status == "approved"
    finally:
        await db.close()


@pytest.mark.integration
async def test_checkpoint_persists_across_app_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "checkpoints.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"

    plan_json = json.dumps(
        {
            "task_id": "task_restart",
            "goal": "Generate and approve code",
            "subtasks": [
                {
                    "id": "s_dev",
                    "description": "Produce code proposal",
                    "assigned_agent": "developer",
                    "dependencies": [],
                }
            ],
        }
    )
    dev_json = json.dumps(
        {
            "subtask_id": "s_dev",
            "architecture_analysis": "Modular",
            "implementation_strategy": "Service pattern",
            "proposed_changes": ["Add handler"],
            "code_artifacts": [{"filename": "mod.py", "content": "x = 1"}],
            "identified_risks": [],
            "requires_execution_approval": True,
            "recommended_actions": ["Deploy"],
        }
    )
    review_json = json.dumps(
        {
            "approved": True,
            "score": 0.95,
            "issues": [],
            "feedback": "Verified across restart.",
            "requires_revision": False,
        }
    )

    # First "process" runs until HITL interrupt and shuts down DB connection
    db1 = DatabaseManager(db_url)
    await db1.create_schema()
    wf_id: str
    try:
        cp1 = DatabaseCheckpointer(db1)
        model1 = _PersistentStubLLM(responses=[plan_json, dev_json])
        framework1 = AgentFlow(
            model=model1,
            settings=AgentFlowSettings(_env_file=None, require_approval_for_code_execution=True),
            checkpointer=cp1,
        )
        paused = await framework1.run("Build module")
        assert paused.status == ExecutionStatus.WAITING_FOR_APPROVAL
        wf_id = paused.workflow_id
    finally:
        await db1.close()

    # Second "process" boots fresh DatabaseManager + AgentFlow and resumes from DB checkpoint
    db2 = DatabaseManager(db_url)
    try:
        cp2 = DatabaseCheckpointer(db2)
        model2 = _PersistentStubLLM(responses=[review_json])
        framework2 = AgentFlow(
            model=model2,
            settings=AgentFlowSettings(_env_file=None, require_approval_for_code_execution=True),
            checkpointer=cp2,
        )
        state_snapshot = await framework2.get_state(wf_id)
        assert state_snapshot is not None
        assert "s_dev" in state_snapshot["agent_outputs"]

        resumed = await framework2.resume(wf_id, resume_payload={"approved": True})
        assert resumed.status == ExecutionStatus.COMPLETED
        assert resumed.approval_status == ApprovalStatus.APPROVED
        assert resumed.review_results[-1]["score"] == 0.95
    finally:
        await db2.close()

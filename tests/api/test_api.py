"""FastAPI endpoint tests covering auth, IDOR protection, workflows, approvals, and health."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agentflow.api import create_app
from agentflow.config import AgentFlowSettings
from agentflow.database import DatabaseCheckpointer, DatabaseManager
from agentflow.orchestration import AgentFlow

if TYPE_CHECKING:
    from pathlib import Path


class _APIMockLLM(BaseChatModel):
    responses: list[str]

    @property
    def _llm_type(self) -> str:
        return "api-mock-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(content=self.responses.pop(0))
        return ChatResult(generations=[ChatGeneration(message=msg)])


async def _register_and_login(
    client: httpx.AsyncClient,
    *,
    username: str,
    email: str,
    password: str = "StrongPass123!",
) -> str:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"username": username, "email": email, "password": password},
    )
    assert reg.status_code == 201
    login = await client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    assert login.status_code == 200
    return str(login.json()["access_token"])


@pytest.mark.api
async def test_api_auth_workflow_lifecycle_idor_and_approvals(tmp_path: Path) -> None:
    db = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'api_test.db'}")
    await db.create_schema()

    plan_json = json.dumps(
        {
            "task_id": "task_api_1",
            "goal": "Generate module with approval",
            "subtasks": [
                {
                    "id": "s1",
                    "description": "Write Python module",
                    "assigned_agent": "developer",
                    "dependencies": [],
                }
            ],
        }
    )
    dev_json = json.dumps(
        {
            "subtask_id": "s1",
            "architecture_analysis": "Modular API",
            "implementation_strategy": "Service + Router",
            "proposed_changes": ["Add route"],
            "code_artifacts": [{"filename": "svc.py", "content": "def ok(): return True"}],
            "identified_risks": [],
            "requires_execution_approval": True,
            "recommended_actions": ["Review code"],
        }
    )
    review_json = json.dumps(
        {
            "approved": True,
            "score": 0.93,
            "issues": [],
            "feedback": "Looks great.",
            "requires_revision": False,
        }
    )

    settings = AgentFlowSettings(
        _env_file=None,
        jwt_secret_key="test-secret-key-at-least-32-characters-long",
        require_approval_for_code_execution=True,
    )
    framework = AgentFlow(
        model=_APIMockLLM(responses=[plan_json, dev_json, review_json]),
        settings=settings,
        checkpointer=DatabaseCheckpointer(db),
    )
    app = create_app(settings=settings, db_manager=db, framework=framework)

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                # Health & Readiness
                health = await client.get("/api/v1/health")
                assert health.status_code == 200
                ready = await client.get("/api/v1/ready")
                assert ready.status_code == 200
                assert ready.json()["database"] == "ok"

                # Unauthenticated requests rejected
                unauth = await client.get("/api/v1/workflows")
                assert unauth.status_code == 401

                # Register Alice and Bob
                alice_token = await _register_and_login(
                    client, username="alice", email="alice@example.com"
                )
                bob_token = await _register_and_login(
                    client, username="bob", email="bob@example.com"
                )
                alice_headers = {"Authorization": f"Bearer {alice_token}"}
                bob_headers = {"Authorization": f"Bearer {bob_token}"}

                # Agents discovery
                agents_res = await client.get("/api/v1/agents", headers=alice_headers)
                assert agents_res.status_code == 200
                assert any(a["name"] == "planner" for a in agents_res.json())

                one_agent = await client.get("/api/v1/agents/planner", headers=alice_headers)
                assert one_agent.status_code == 200

                # Alice starts workflow -> pauses for approval
                create_res = await client.post(
                    "/api/v1/workflows",
                    headers=alice_headers,
                    json={
                        "user_input": "Build an API service",
                        "idempotency_key": "req-001",
                    },
                )
                assert create_res.status_code == 201
                wf = create_res.json()
                wf_id = wf["id"]
                approval_id = wf["pending_approval_id"]
                assert wf["status"] == "waiting_for_approval"
                assert approval_id is not None

                # Idempotency returns same workflow without re-running LLM
                idem_res = await client.post(
                    "/api/v1/workflows",
                    headers=alice_headers,
                    json={
                        "user_input": "Build an API service",
                        "idempotency_key": "req-001",
                    },
                )
                assert idem_res.status_code == 201
                assert idem_res.json()["id"] == wf_id

                # Bob cannot access Alice's workflow (IDOR prevention)
                bob_get = await client.get(f"/api/v1/workflows/{wf_id}", headers=bob_headers)
                assert bob_get.status_code == 403

                # Alice lists her workflows
                list_res = await client.get(
                    "/api/v1/workflows?page=1&page_size=10",
                    headers=alice_headers,
                )
                assert list_res.status_code == 200
                assert list_res.json()["total"] == 1

                # Alice approves via /approvals/{approval_id}
                approve_res = await client.post(
                    f"/api/v1/approvals/{approval_id}",
                    headers=alice_headers,
                    json={"approved": True, "note": "Ship it"},
                )
                assert approve_res.status_code == 200
                assert approve_res.json()["status"] == "approved"
                assert approve_res.json()["workflow_status"] == "completed"

                # Events endpoint
                events_res = await client.get(
                    f"/api/v1/workflows/{wf_id}/events", headers=alice_headers
                )
                assert events_res.status_code == 200
                assert len(events_res.json()) >= 2
    finally:
        await db.close()


@pytest.mark.api
async def test_api_cancel_and_request_size_limit(tmp_path: Path) -> None:
    db = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'api_cancel.db'}")
    await db.create_schema()

    plan_json = json.dumps(
        {
            "task_id": "task_cancel",
            "goal": "Sensitive step",
            "subtasks": [
                {
                    "id": "s1",
                    "description": "High impact",
                    "assigned_agent": "developer",
                    "dependencies": [],
                    "requires_approval": True,
                }
            ],
        }
    )
    settings = AgentFlowSettings(
        _env_file=None,
        jwt_secret_key="test-secret-key-at-least-32-characters-long",
        max_request_body_bytes=2048,
    )
    framework = AgentFlow(
        model=_APIMockLLM(responses=[plan_json]),
        settings=settings,
        checkpointer=DatabaseCheckpointer(db),
    )
    app = create_app(settings=settings, db_manager=db, framework=framework)

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                token = await _register_and_login(
                    client, username="carol", email="carol@example.com"
                )
                headers = {"Authorization": f"Bearer {token}"}

                wf_res = await client.post(
                    "/api/v1/workflows",
                    headers=headers,
                    json={"user_input": "Do sensitive work"},
                )
                wf_id = wf_res.json()["id"]
                assert wf_res.json()["status"] == "waiting_for_approval"

                cancel_res = await client.post(
                    f"/api/v1/workflows/{wf_id}/cancel",
                    headers=headers,
                )
                assert cancel_res.status_code == 200
                assert cancel_res.json()["status"] == "cancelled"

                oversized = await client.post(
                    "/api/v1/workflows",
                    headers=headers,
                    json={"user_input": "x" * 5000},
                )
                assert oversized.status_code == 413
    finally:
        await db.close()

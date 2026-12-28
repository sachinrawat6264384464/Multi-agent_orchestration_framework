"""LangGraph orchestration node implementations."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from langgraph.types import interrupt

from agentflow.agents import (
    AgentExecutionContext,
    BaseAgent,
    DevelopmentReport,
    ExecutionPlan,
    PlannerAgent,
    ReviewResult,
)
from agentflow.exceptions import (
    AgentFlowError,
    AgentTimeoutError,
    ErrorCode,
    InvalidPlanError,
    is_retryable_exception,
)
from agentflow.observability import bind_observability_context, get_logger
from agentflow.orchestration.state import (
    AgentState,
    ApprovalStatus,
    ExecutionStatus,
    build_transition_record,
    utc_iso_now,
)
from agentflow.security import contains_prompt_injection_signals

if TYPE_CHECKING:
    from agentflow.config import AgentFlowSettings

EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]

_logger = get_logger(__name__)


class OrchestrationNodes:
    """Cohesive node handlers invoked by the LangGraph orchestration graph."""

    def __init__(
        self,
        *,
        agents: dict[str, BaseAgent],
        settings: AgentFlowSettings,
        event_callback: EventCallback | None = None,
    ) -> None:
        self._agents = agents
        self._settings = settings
        self._event_callback = event_callback

    async def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._event_callback is not None:
            await self._event_callback(event_type, payload)

    async def observe(self, state: AgentState) -> dict[str, Any]:
        """OBSERVE node: initialize runtime metadata and capture initial observation."""
        wf_id = state["workflow_id"]
        corr_id = state.get("correlation_id", "")
        with bind_observability_context(workflow_id=wf_id, correlation_id=corr_id):
            _logger.info("workflow_node_observe", task_id=state.get("task_id"))
        await self._emit("workflow.observed", {"workflow_id": wf_id})
        return {
            "execution_status": ExecutionStatus.RUNNING.value,
            "timestamps": {"started_at": utc_iso_now()},
            "execution_history": [
                build_transition_record("observe", status=ExecutionStatus.RUNNING.value)
            ],
        }

    async def understand(self, state: AgentState) -> dict[str, Any]:
        """UNDERSTAND node: sanitize user input and inspect for prompt-injection signals."""
        raw_input = state.get("user_input", "")
        flagged = contains_prompt_injection_signals(raw_input)
        if flagged:
            _logger.warning(
                "prompt_injection_signal_detected",
                workflow_id=state.get("workflow_id"),
            )
        return {
            "task_description": raw_input.strip(),
            "execution_history": [
                build_transition_record(
                    "understand",
                    status="ok",
                    detail={"injection_signal_detected": flagged},
                )
            ],
        }

    async def plan(self, state: AgentState) -> dict[str, Any]:
        """PLAN node: invoke PlannerAgent to decompose the task into subtasks."""
        planner = self._agents.get("planner")
        if planner is None:
            return {
                "error_details": {
                    "error_code": ErrorCode.WORKFLOW_EXECUTION_ERROR.value,
                    "message": "No planner agent registered.",
                    "retryable": False,
                },
                "execution_history": [build_transition_record("plan", status="failed")],
            }

        if isinstance(planner, PlannerAgent):
            worker_names = [
                *[k for k in self._agents if k != "planner"],
                "communication_automation",
            ]
            planner.set_available_agents(worker_names)

        wf_uuid = UUID(state["workflow_id"])
        feedback_context: dict[str, Any] = dict(state.get("context_data") or {})
        if state.get("review_results"):
            feedback_context["prior_reviews"] = state["review_results"]

        ctx = AgentExecutionContext(
            workflow_id=wf_uuid,
            task_id=state["task_id"],
            user_input=state["user_input"],
            instruction=(
                "Create or revise a validated execution plan to accomplish the user goal."
            ),
            context_data=feedback_context,
            previous_outputs=dict(state.get("agent_outputs") or {}),
            correlation_id=state.get("correlation_id"),
        )

        try:
            with bind_observability_context(
                workflow_id=state["workflow_id"],
                correlation_id=state.get("correlation_id"),
                agent_name="planner",
            ):
                plan_result = await asyncio.wait_for(
                    planner.execute(ctx),
                    timeout=self._settings.agent_timeout_seconds,
                )
        except TimeoutError:
            err = AgentTimeoutError("PlannerAgent timed out")
            return {
                "error_details": err.to_dict(include_internal=True),
                "execution_history": [build_transition_record("plan", status="timeout")],
            }
        except Exception as exc:
            return {
                "error_details": _serialize_exception(exc),
                "execution_history": [build_transition_record("plan", status="error")],
            }

        plan_dict = plan_result.model_dump(mode="json")
        subtasks = list(plan_dict.get("subtasks", []))
        return {
            "execution_plan": plan_dict,
            "subtasks": subtasks,
            "current_agent": "planner",
            "error_details": None,
            "execution_history": [
                build_transition_record(
                    "plan",
                    status="ok",
                    detail={"subtask_count": len(subtasks)},
                )
            ],
        }

    async def validate_plan(self, state: AgentState) -> dict[str, Any]:
        """VALIDATE PLAN node: re-validate plan DAG and agent assignments."""
        raw_plan = state.get("execution_plan")
        if not raw_plan:
            return {
                "error_details": InvalidPlanError("Missing execution plan").to_dict(
                    include_internal=True
                ),
                "execution_history": [build_transition_record("validate_plan", status="failed")],
            }
        try:
            plan = ExecutionPlan.model_validate(raw_plan)
            allowed_targets = set(self._agents.keys()) | {"communication_automation"}
            unknown = [
                st.assigned_agent
                for st in plan.subtasks
                if st.assigned_agent not in allowed_targets
            ]
            if unknown:
                raise InvalidPlanError(
                    f"Plan references unregistered agent(s): {sorted(set(unknown))}"
                )
        except Exception as exc:
            return {
                "error_details": _serialize_exception(exc),
                "execution_history": [build_transition_record("validate_plan", status="failed")],
            }

        return {
            "execution_plan": plan.model_dump(mode="json"),
            "subtasks": [st.model_dump(mode="json") for st in plan.subtasks],
            "error_details": None,
            "execution_history": [
                build_transition_record(
                    "validate_plan",
                    status="ok",
                    detail={"parallel_waves": plan.parallel_groups},
                )
            ],
        }

    async def select_agents(self, state: AgentState) -> dict[str, Any]:
        """SELECT AGENTS node: determine next parallelizable wave of ready subtasks."""
        completed = set(state.get("completed_subtasks") or [])
        subtasks = state.get("subtasks") or []
        ready_ids: list[str] = []
        assigned: list[str] = []

        for st in subtasks:
            sid = str(st["id"])
            if sid in completed:
                continue
            deps = set(st.get("dependencies") or [])
            if deps.issubset(completed):
                ready_ids.append(sid)
                agent_name = str(st["assigned_agent"])
                if agent_name not in assigned:
                    assigned.append(agent_name)

        return {
            "pending_subtasks": ready_ids,
            "assigned_agents": assigned,
            "execution_history": [
                build_transition_record(
                    "select_agents",
                    status="ok",
                    detail={"ready_subtasks": ready_ids, "assigned_agents": assigned},
                )
            ],
        }

    async def delegate_tasks(self, state: AgentState) -> dict[str, Any]:
        """DELEGATE TASKS node: emit structured task assignment messages."""
        pending = set(state.get("pending_subtasks") or [])
        subtasks = [st for st in (state.get("subtasks") or []) if st["id"] in pending]
        messages = [
            {
                "message_id": str(uuid4()),
                "sender": "orchestrator",
                "receiver": st["assigned_agent"],
                "workflow_id": state["workflow_id"],
                "task_id": state["task_id"],
                "message_type": "task_assignment",
                "content": {
                    "subtask_id": st["id"],
                    "description": st["description"],
                    "priority": st.get("priority", "medium"),
                },
                "timestamp": utc_iso_now(),
                "correlation_id": state.get("correlation_id"),
            }
            for st in subtasks
        ]
        return {
            "intermediate_messages": messages,
            "execution_history": [
                build_transition_record(
                    "delegate_tasks",
                    status="ok",
                    detail={"delegated": [st["id"] for st in subtasks]},
                )
            ],
        }

    async def execute_agents(self, state: AgentState) -> dict[str, Any]:
        """EXECUTE AGENTS node: execute a single assigned subtask (supports parallel Send)."""
        subtask = state.get("current_subtask")
        if not subtask:
            pending = state.get("pending_subtasks") or []
            all_subtasks = {str(st["id"]): st for st in (state.get("subtasks") or [])}
            if not pending or pending[0] not in all_subtasks:
                return {
                    "execution_history": [
                        build_transition_record("execute_agents", status="skipped")
                    ]
                }
            subtask = all_subtasks[pending[0]]

        subtask_id = str(subtask["id"])
        agent_name = str(subtask["assigned_agent"])
        approved_subtasks = set(state.get("approved_subtasks") or [])

        if subtask.get("requires_approval") and subtask_id not in approved_subtasks:
            return {
                "pending_approvals": [
                    {
                        "subtask_id": subtask_id,
                        "agent": agent_name,
                        "reason": "Subtask marked as requiring human approval before execution.",
                    }
                ],
                "execution_history": [
                    build_transition_record(
                        "execute_agents",
                        status="approval_required",
                        detail={"subtask_id": subtask_id, "agent": agent_name},
                    )
                ],
            }

        agent = self._agents.get(agent_name)
        if agent is None:
            return {
                "subtask_errors": [
                    {
                        "subtask_id": subtask_id,
                        "error_code": ErrorCode.WORKFLOW_EXECUTION_ERROR.value,
                        "message": f"Agent '{agent_name}' is not registered.",
                        "retryable": False,
                    }
                ]
            }

        ctx = AgentExecutionContext(
            workflow_id=UUID(state["workflow_id"]),
            task_id=state["task_id"],
            subtask_id=subtask_id,
            user_input=state["user_input"],
            instruction=str(subtask["description"]),
            context_data=dict(state.get("context_data") or {}),
            previous_outputs=dict(state.get("agent_outputs") or {}),
            correlation_id=state.get("correlation_id"),
        )

        try:
            with bind_observability_context(
                workflow_id=state["workflow_id"],
                correlation_id=state.get("correlation_id"),
                agent_name=agent_name,
            ):
                output_model = await asyncio.wait_for(
                    agent.execute(ctx),
                    timeout=self._settings.agent_timeout_seconds,
                )
        except TimeoutError:
            return {
                "subtask_errors": [
                    {
                        "subtask_id": subtask_id,
                        "agent": agent_name,
                        "error_code": ErrorCode.AGENT_TIMEOUT.value,
                        "message": f"Agent '{agent_name}' timed out on '{subtask_id}'.",
                        "retryable": True,
                    }
                ],
                "execution_history": [
                    build_transition_record(
                        "execute_agents",
                        status="timeout",
                        detail={"subtask_id": subtask_id, "agent": agent_name},
                    )
                ],
            }
        except Exception as exc:
            serialized = _serialize_exception(exc)
            serialized["subtask_id"] = subtask_id
            serialized["agent"] = agent_name
            return {
                "subtask_errors": [serialized],
                "execution_history": [
                    build_transition_record(
                        "execute_agents",
                        status="error",
                        detail={"subtask_id": subtask_id, "agent": agent_name},
                    )
                ],
            }

        output_dict = output_model.model_dump()
        pending_approvals: list[dict[str, Any]] = []
        if (
            isinstance(output_model, DevelopmentReport)
            and output_model.requires_execution_approval
            and self._settings.require_approval_for_code_execution
            and subtask_id not in approved_subtasks
        ):
            pending_approvals.append(
                {
                    "subtask_id": subtask_id,
                    "agent": agent_name,
                    "reason": "DeveloperAgent proposed code or actions requiring human approval.",
                }
            )

        result_msg = {
            "message_id": str(uuid4()),
            "sender": agent_name,
            "receiver": "orchestrator",
            "workflow_id": state["workflow_id"],
            "task_id": state["task_id"],
            "message_type": "result",
            "content": {"subtask_id": subtask_id, "output": output_dict},
            "timestamp": utc_iso_now(),
            "correlation_id": state.get("correlation_id"),
        }

        return {
            "current_agent": agent_name,
            "agent_outputs": {subtask_id: output_dict},
            "completed_subtasks": [subtask_id],
            "intermediate_messages": [result_msg],
            "pending_approvals": pending_approvals,
            "execution_history": [
                build_transition_record(
                    "execute_agents",
                    status="ok",
                    detail={"subtask_id": subtask_id, "agent": agent_name},
                )
            ],
        }

    async def collect_results(self, state: AgentState) -> dict[str, Any]:
        """COLLECT RESULTS node: inspect parallel outputs, errors, and approval gates."""
        errors = state.get("subtask_errors") or []
        completed = set(state.get("completed_subtasks") or [])
        failed_new = [e for e in errors if e.get("subtask_id") not in completed]
        if failed_new:
            return {
                "error_details": failed_new[0],
                "execution_history": [
                    build_transition_record("collect_results", status="error_detected")
                ],
            }

        pending_approvals = [
            req
            for req in (state.get("pending_approvals") or [])
            if req.get("subtask_id") not in set(state.get("approved_subtasks") or [])
        ]
        if pending_approvals and state.get("approval_status") != ApprovalStatus.APPROVED.value:
            return {
                "approval_status": ApprovalStatus.PENDING.value,
                "approval_request": pending_approvals[0],
                "execution_history": [
                    build_transition_record("collect_results", status="approval_pending")
                ],
            }

        return {
            "error_details": None,
            "execution_history": [
                build_transition_record(
                    "collect_results",
                    status="ok",
                    detail={"completed_count": len(completed)},
                )
            ],
        }

    async def review_results(self, state: AgentState) -> dict[str, Any]:
        """REVIEW RESULTS node: run ReviewerAgent across all collected subtask outputs."""
        reviewer = self._agents.get("reviewer")
        next_iteration = int(state.get("iteration_count", 0)) + 1

        if reviewer is None:
            fallback = ReviewResult(
                approved=True,
                score=1.0,
                issues=[],
                feedback="No reviewer registered; auto-approved.",
                requires_revision=False,
            )
            return {
                "review_results": [fallback.model_dump()],
                "iteration_count": next_iteration,
                "execution_history": [
                    build_transition_record("review_results", status="auto_approved")
                ],
            }

        ctx = AgentExecutionContext(
            workflow_id=UUID(state["workflow_id"]),
            task_id=state["task_id"],
            user_input=state["user_input"],
            instruction="Review all agent outputs against the user task and execution plan.",
            context_data={
                "execution_plan": state.get("execution_plan"),
                "iteration": next_iteration,
            },
            previous_outputs=dict(state.get("agent_outputs") or {}),
            correlation_id=state.get("correlation_id"),
        )

        try:
            with bind_observability_context(
                workflow_id=state["workflow_id"],
                correlation_id=state.get("correlation_id"),
                agent_name="reviewer",
            ):
                review = await asyncio.wait_for(
                    reviewer.execute(ctx),
                    timeout=self._settings.agent_timeout_seconds,
                )
        except Exception as exc:
            return {
                "error_details": _serialize_exception(exc),
                "iteration_count": next_iteration,
                "execution_history": [build_transition_record("review_results", status="error")],
            }

        return {
            "current_agent": "reviewer",
            "review_results": [review.model_dump()],
            "iteration_count": next_iteration,
            "error_details": None,
            "execution_history": [
                build_transition_record(
                    "review_results",
                    status="approved" if getattr(review, "approved", False) else "rejected",
                    detail={"score": getattr(review, "score", None)},
                )
            ],
        }

    async def wait_for_human(self, state: AgentState) -> dict[str, Any]:
        """WAIT FOR HUMAN node: pause workflow using LangGraph interrupt for approval."""
        req = state.get("approval_request") or {
            "reason": "Human approval required before proceeding.",
        }
        decision = interrupt(
            {
                "workflow_id": state["workflow_id"],
                "task_id": state["task_id"],
                "approval_request": req,
            }
        )

        approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
        subtask_id = req.get("subtask_id")
        if approved:
            updates: dict[str, Any] = {
                "approval_status": ApprovalStatus.APPROVED.value,
                "execution_status": ExecutionStatus.RUNNING.value,
                "execution_history": [
                    build_transition_record("wait_for_human", status="approved")
                ],
            }
            if isinstance(subtask_id, str):
                updates["approved_subtasks"] = [subtask_id]
            return updates

        reason = (
            decision.get("reason", "Human reviewer rejected the request.")
            if isinstance(decision, dict)
            else "Human reviewer rejected the request."
        )
        return {
            "approval_status": ApprovalStatus.REJECTED.value,
            "execution_status": ExecutionStatus.CANCELLED.value,
            "error_details": {
                "error_code": ErrorCode.WORKFLOW_CANCELLED.value,
                "message": str(reason),
                "retryable": False,
            },
            "execution_history": [
                build_transition_record("wait_for_human", status="rejected")
            ],
        }

    async def recover(self, state: AgentState) -> dict[str, Any]:
        """RECOVERY node: evaluate retryability and increment retry counter safely."""
        err = state.get("error_details") or {}
        retry_count = int(state.get("retry_count", 0))
        retryable = bool(err.get("retryable", False))
        can_retry = retryable and retry_count < self._settings.max_retries

        if can_retry:
            return {
                "retry_count": retry_count + 1,
                "error_details": None,
                "execution_history": [
                    build_transition_record(
                        "recover",
                        status="retrying",
                        detail={"retry_attempt": retry_count + 1},
                    )
                ],
            }

        return {
            "execution_status": ExecutionStatus.FAILED.value,
            "execution_history": [
                build_transition_record(
                    "recover",
                    status="exhausted",
                    detail={"retry_count": retry_count},
                )
            ],
        }

    async def finalize(self, state: AgentState) -> dict[str, Any]:
        """FINALIZE node: assemble final structured response and terminal status."""
        if state.get("cancelled") or state.get("approval_status") == ApprovalStatus.REJECTED.value:
            status = ExecutionStatus.CANCELLED.value
        elif state.get("error_details") is not None:
            status = ExecutionStatus.FAILED.value
        else:
            status = ExecutionStatus.COMPLETED.value

        reviews = state.get("review_results") or []
        latest_review = reviews[-1] if reviews else None
        final_response = {
            "workflow_id": state["workflow_id"],
            "task_id": state["task_id"],
            "status": status,
            "goal": (state.get("execution_plan") or {}).get("goal", state.get("user_input")),
            "outputs": state.get("agent_outputs") or {},
            "review": latest_review,
            "error": state.get("error_details"),
        }
        return {
            "execution_status": status,
            "final_response": final_response,
            "timestamps": {"completed_at": utc_iso_now()},
            "execution_history": [
                build_transition_record("finalize", status=status)
            ],
        }


def _serialize_exception(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, AgentFlowError):
        return exc.to_dict(include_internal=True)
    return {
        "error_code": ErrorCode.WORKFLOW_EXECUTION_ERROR.value,
        "message": str(exc),
        "retryable": is_retryable_exception(exc),
    }

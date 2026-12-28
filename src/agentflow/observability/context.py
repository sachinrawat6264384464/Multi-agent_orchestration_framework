"""Observability context propagation via contextvars."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Iterator

_correlation_id_var: ContextVar[str | None] = ContextVar("correlation_id", default=None)
_trace_id_var: ContextVar[str | None] = ContextVar("trace_id", default=None)
_workflow_id_var: ContextVar[str | None] = ContextVar("workflow_id", default=None)
_agent_name_var: ContextVar[str | None] = ContextVar("agent_name", default=None)


def new_correlation_id() -> str:
    """Generate a new UUID4 correlation identifier."""
    return str(uuid4())


def get_observability_context() -> dict[str, str]:
    """Return currently bound correlation, trace, workflow, and agent identifiers."""
    ctx: dict[str, str] = {}
    if (cid := _correlation_id_var.get()) is not None:
        ctx["correlation_id"] = cid
    if (tid := _trace_id_var.get()) is not None:
        ctx["trace_id"] = tid
    if (wid := _workflow_id_var.get()) is not None:
        ctx["workflow_id"] = wid
    if (agent := _agent_name_var.get()) is not None:
        ctx["agent_name"] = agent
    return ctx


@contextmanager
def bind_observability_context(
    *,
    correlation_id: str | None = None,
    trace_id: str | None = None,
    workflow_id: str | None = None,
    agent_name: str | None = None,
) -> Iterator[dict[str, str]]:
    """Temporarily bind observability IDs for the current async/thread context."""
    tokens: list[tuple[ContextVar[str | None], Any]] = []
    if correlation_id is not None:
        tokens.append((_correlation_id_var, _correlation_id_var.set(correlation_id)))
    if trace_id is not None:
        tokens.append((_trace_id_var, _trace_id_var.set(trace_id)))
    if workflow_id is not None:
        tokens.append((_workflow_id_var, _workflow_id_var.set(workflow_id)))
    if agent_name is not None:
        tokens.append((_agent_name_var, _agent_name_var.set(agent_name)))
    try:
        yield get_observability_context()
    finally:
        for var, token in reversed(tokens):
            var.reset(token)

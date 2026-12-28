"""Unit tests for structured logging, contextvars, and secret redaction."""

from __future__ import annotations

import json
import logging

import pytest

from agentflow.observability import (
    bind_observability_context,
    configure_logging,
    get_logger,
    get_observability_context,
    new_correlation_id,
    redact_string,
    redact_value,
)


@pytest.mark.unit
def test_observability_context_binding_and_reset() -> None:
    assert get_observability_context() == {}
    cid = new_correlation_id()
    with bind_observability_context(
        correlation_id=cid,
        trace_id="trace-1",
        workflow_id="wf-1",
        agent_name="planner",
    ) as bound:
        assert bound["correlation_id"] == cid
        assert bound["agent_name"] == "planner"
        assert get_observability_context()["workflow_id"] == "wf-1"

    assert get_observability_context() == {}


@pytest.mark.unit
def test_secret_redaction_for_keys_and_inline_patterns() -> None:
    raw = {
        "api_key": "super-secret",
        "nested": {"password": "pw", "dsn": "postgresql+psycopg://user:pass123@db:5432/app"},
        "note": "Authorization Bearer abc.def.ghi and sk-1234567890abcdef",
        "safe": "ok",
    }
    redacted = redact_value(raw)
    assert redacted["api_key"] == "***REDACTED***"
    assert redacted["nested"]["password"] == "***REDACTED***"
    assert redacted["nested"]["dsn"] == "***REDACTED***"
    assert "abc.def.ghi" not in redacted["note"]
    assert "sk-1234567890abcdef" not in redacted["note"]
    assert redacted["safe"] == "ok"
    assert "pass123" not in redact_string("postgresql+psycopg://u:pass123@localhost/db")


@pytest.mark.unit
def test_json_logging_outputs_correlation_id_and_redacts_secrets(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="INFO", log_format="json")
    logger = get_logger("agentflow.test")
    with bind_observability_context(correlation_id="corr-123"):
        logger.info("workflow_started", api_key="secret-xyz", status="running")

    captured = capsys.readouterr().out.strip().splitlines()
    logging.getLogger().handlers.clear()
    assert captured
    payload = json.loads(captured[-1])
    assert payload["event"] == "workflow_started"
    assert payload["correlation_id"] == "corr-123"
    assert payload["api_key"] == "***REDACTED***"
    assert payload["status"] == "running"

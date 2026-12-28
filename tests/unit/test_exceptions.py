"""Unit tests for structured AgentFlow exceptions and retry classification."""

from __future__ import annotations

import pytest

from agentflow.exceptions import (
    AgentFlowError,
    ErrorCode,
    InvalidPlanError,
    LLMProviderError,
    ToolPermissionError,
    is_retryable_exception,
)


@pytest.mark.unit
def test_exception_serialization_hides_internal_details_by_default() -> None:
    err = LLMProviderError(
        "OpenAI returned 503 with internal trace xyz",
        details={"endpoint": "https://api.example.internal"},
    )
    public_payload = err.to_dict(include_internal=False)
    assert public_payload["error_code"] == ErrorCode.LLM_PROVIDER_ERROR
    assert public_payload["message"] == "Upstream model provider request failed."
    assert public_payload["retryable"] is True
    assert "details" not in public_payload

    internal_payload = err.to_dict(include_internal=True)
    assert "xyz" in internal_payload["message"]
    assert internal_payload["details"]["endpoint"] == "https://api.example.internal"


@pytest.mark.unit
def test_retry_classification() -> None:
    assert is_retryable_exception(LLMProviderError("rate limited")) is True
    assert is_retryable_exception(InvalidPlanError("cycle detected")) is True
    assert is_retryable_exception(ToolPermissionError("denied")) is False
    assert is_retryable_exception(TimeoutError("timed out")) is True
    assert is_retryable_exception(ValueError("bad input")) is False


@pytest.mark.unit
def test_base_error_override_flags() -> None:
    err = AgentFlowError(
        "custom failure",
        code=ErrorCode.VALIDATION_ERROR,
        retryable=False,
        http_status=422,
    )
    assert err.code == ErrorCode.VALIDATION_ERROR
    assert err.http_status == 422
    assert err.retryable is False

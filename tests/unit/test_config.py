"""Unit tests for AgentFlow configuration and environment validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentflow.config import AgentFlowSettings, Environment, LogFormat, get_settings


@pytest.mark.unit
def test_default_settings_load_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTFLOW_ENV", raising=False)
    settings = AgentFlowSettings(_env_file=None)
    assert settings.env == Environment.DEVELOPMENT
    assert settings.api_prefix == "/api/v1"
    assert settings.allow_code_execution is False
    assert settings.require_approval_for_code_execution is True


@pytest.mark.unit
def test_settings_env_override_and_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTFLOW_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("AGENTFLOW_MODEL_NAME", "claude-3-5-sonnet-latest")
    monkeypatch.setenv("AGENTFLOW_LOG_FORMAT", "console")
    monkeypatch.setenv("AGENTFLOW_API_PREFIX", "/api/v2/")

    settings = get_settings()
    assert settings.model_provider == "anthropic"
    assert settings.model_name == "claude-3-5-sonnet-latest"
    assert settings.log_format == LogFormat.CONSOLE
    assert settings.api_prefix == "/api/v2"


@pytest.mark.unit
def test_production_rejects_default_jwt_secret() -> None:
    with pytest.raises(ValidationError, match="AGENTFLOW_JWT_SECRET_KEY"):
        AgentFlowSettings(
            _env_file=None,
            env=Environment.PRODUCTION,
        )


@pytest.mark.unit
def test_production_accepts_strong_jwt_secret() -> None:
    settings = AgentFlowSettings(
        _env_file=None,
        env=Environment.PRODUCTION,
        jwt_secret_key="a-very-strong-production-secret-at-least-32-chars",
    )
    assert settings.env == Environment.PRODUCTION


@pytest.mark.unit
def test_redacted_summary_masks_secrets() -> None:
    settings = AgentFlowSettings(_env_file=None)
    summary = settings.redacted_summary()
    assert summary["database_url"] == "***REDACTED***"
    assert summary["jwt_secret_key"] == "***REDACTED***"

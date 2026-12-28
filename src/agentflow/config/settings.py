"""Environment-driven application configuration for AgentFlow."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_INSECURE_DEFAULT_JWT = "change-me-in-production-use-at-least-32-random-bytes"


class Environment(StrEnum):
    """Deployment environment identifiers."""

    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"


class LogFormat(StrEnum):
    """Supported structured logging output formats."""

    JSON = "json"
    CONSOLE = "console"


class AgentFlowSettings(BaseSettings):
    """Centralized settings loaded from environment variables or `.env` files."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTFLOW_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    env: Environment = Environment.DEVELOPMENT
    debug: bool = False
    app_name: str = "AgentFlow"
    api_prefix: str = "/api/v1"

    # LLM Provider Configuration (provider-independent via LangChain)
    model_provider: str = Field(default="openai", min_length=1)
    model_name: str = Field(default="gpt-4o-mini", min_length=1)
    model_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    model_max_tokens: int = Field(default=2048, ge=1, le=200_000)
    model_timeout_seconds: float = Field(default=60.0, gt=0.0)

    # Database
    database_url: SecretStr = Field(
        default=SecretStr("postgresql+psycopg://agentflow:agentflow@localhost:5432/agentflow")
    )
    db_pool_size: int = Field(default=10, ge=1, le=200)
    db_max_overflow: int = Field(default=20, ge=0, le=200)
    db_pool_timeout: float = Field(default=30.0, gt=0.0)
    db_echo_sql: bool = False

    # Optional Redis & ARQ
    redis_url: SecretStr | None = None
    enable_redis_worker: bool = False

    # Orchestration & Execution Limits
    max_iterations: int = Field(default=15, ge=1, le=200)
    recursion_limit: int = Field(default=40, ge=5, le=500)
    max_retries: int = Field(default=3, ge=0, le=20)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0.0, le=60.0)
    retry_max_delay_seconds: float = Field(default=10.0, gt=0.0, le=300.0)
    task_timeout_seconds: float = Field(default=300.0, gt=0.0)
    agent_timeout_seconds: float = Field(default=90.0, gt=0.0)

    # Security
    jwt_secret_key: SecretStr = Field(default=SecretStr(_INSECURE_DEFAULT_JWT))
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(default=60, ge=1, le=43_200)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    rate_limit_per_minute: int = Field(default=120, ge=1, le=100_000)
    max_request_body_bytes: int = Field(default=1_048_576, ge=1024, le=52_428_800)
    allow_code_execution: bool = False
    require_approval_for_code_execution: bool = True

    # Observability
    log_level: str = "INFO"
    log_format: LogFormat = LogFormat.JSON
    langsmith_enabled: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "agentflow"

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.upper().strip()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return normalized

    @field_validator("api_prefix")
    @classmethod
    def _validate_api_prefix(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped.startswith("/"):
            raise ValueError("api_prefix must start with '/'")
        return stripped.rstrip("/") or "/api/v1"

    @model_validator(mode="after")
    def _validate_production_secrets(self) -> AgentFlowSettings:
        if self.env == Environment.PRODUCTION:
            jwt_value = self.jwt_secret_key.get_secret_value()
            if jwt_value == _INSECURE_DEFAULT_JWT or len(jwt_value) < 32:
                raise ValueError(
                    "AGENTFLOW_JWT_SECRET_KEY must be set to a strong >=32-char secret "
                    "in production"
                )
        if self.retry_max_delay_seconds < self.retry_base_delay_seconds:
            raise ValueError("retry_max_delay_seconds must be >= retry_base_delay_seconds")
        return self

    def redacted_summary(self) -> dict[str, Any]:
        """Return a safe configuration summary with all secrets masked."""
        data = self.model_dump()
        for key, value in list(data.items()):
            if isinstance(value, SecretStr):
                data[key] = "***REDACTED***"
        return data


@lru_cache(maxsize=1)
def get_settings() -> AgentFlowSettings:
    """Return a cached settings instance."""
    return AgentFlowSettings()


def clear_settings_cache() -> None:
    """Clear the cached settings instance (useful in tests)."""
    get_settings.cache_clear()

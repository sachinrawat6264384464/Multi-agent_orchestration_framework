"""Optional LangSmith tracing integration controlled strictly via settings/env."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from agentflow.observability import get_logger

if TYPE_CHECKING:
    from agentflow.config import AgentFlowSettings

_logger = get_logger(__name__)


def configure_langsmith(settings: AgentFlowSettings) -> bool:
    """Enable LangSmith tracing only when explicitly configured; never logs secrets."""
    if not settings.langsmith_enabled:
        return False

    api_key = (
        settings.langsmith_api_key.get_secret_value()
        if settings.langsmith_api_key is not None
        else os.getenv("LANGCHAIN_API_KEY", "")
    )
    if not api_key:
        _logger.warning("langsmith_enabled_without_api_key")
        return False

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
    _logger.info("langsmith_tracing_configured", project=settings.langsmith_project)
    return True

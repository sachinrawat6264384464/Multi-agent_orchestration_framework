"""Structured logging configuration with automatic secret redaction."""

from __future__ import annotations

import logging
import re
import sys
from typing import TYPE_CHECKING, Any

import structlog

from agentflow.config.settings import LogFormat
from agentflow.observability.context import get_observability_context

if TYPE_CHECKING:
    from collections.abc import MutableMapping

_REDACTED = "***REDACTED***"

_SENSITIVE_KEY_TOKENS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "auth_header",
    "cookie",
    "private_key",
    "access_key",
    "database_url",
    "dsn",
)

_SENSITIVE_VALUE_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[a-z0-9\-._~+/]+=*"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\b(postgres(?:ql)?(?:\+\w+)?://[^:\s]+:)([^@\s]+)(@)"),
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(token in lowered for token in _SENSITIVE_KEY_TOKENS)


def redact_string(value: str) -> str:
    """Mask inline credential patterns inside log strings."""
    result = value
    result = _SENSITIVE_VALUE_PATTERNS[0].sub(rf"\1{_REDACTED}", result)
    result = _SENSITIVE_VALUE_PATTERNS[1].sub(_REDACTED, result)
    result = _SENSITIVE_VALUE_PATTERNS[2].sub(rf"\1{_REDACTED}\3", result)
    return result


def redact_value(value: Any, *, key: str | None = None) -> Any:
    """Recursively redact sensitive keys and credential patterns."""
    if key is not None and _is_sensitive_key(key):
        return _REDACTED
    if isinstance(value, str):
        return redact_string(value)
    if isinstance(value, dict):
        return {k: redact_value(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    return value


def _inject_context_processor(
    _logger: Any, _method_name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    for k, v in get_observability_context().items():
        event_dict.setdefault(k, v)
    return event_dict


def _redact_secrets_processor(
    _logger: Any, _method_name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    for k, v in list(event_dict.items()):
        event_dict[k] = redact_value(v, key=str(k))
    return event_dict


def configure_logging(
    *,
    level: str = "INFO",
    log_format: LogFormat | str = LogFormat.JSON,
) -> None:
    """Configure structlog and stdlib logging for JSON or console output."""
    resolved_format = (
        log_format if isinstance(log_format, LogFormat) else LogFormat(log_format.lower())
    )
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        _inject_context_processor,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        _redact_secrets_processor,
    ]

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if resolved_format == LogFormat.JSON
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger

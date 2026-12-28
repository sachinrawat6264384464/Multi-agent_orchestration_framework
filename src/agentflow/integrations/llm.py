"""Provider-independent LLM integration built on LangChain interfaces."""

from __future__ import annotations

import importlib
import os
import time
from typing import TYPE_CHECKING, Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel, Field

from agentflow.exceptions import InvalidAgentOutputError, LLMProviderError
from agentflow.observability import get_logger

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from agentflow.config import AgentFlowSettings

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_logger = get_logger(__name__)

_PROVIDER_MAP: dict[str, tuple[str, str, str]] = {
    "openai": ("langchain_openai", "ChatOpenAI", "OPENAI_API_KEY"),
    "anthropic": ("langchain_anthropic", "ChatAnthropic", "ANTHROPIC_API_KEY"),
    "ollama": ("langchain_ollama", "ChatOllama", ""),
    "google_genai": ("langchain_google_genai", "ChatGoogleGenerativeAI", "GOOGLE_API_KEY"),
}


class TokenUsage(BaseModel):
    """Normalized token consumption metadata from an LLM response."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class LLMCallMetadata(BaseModel):
    """Execution telemetry captured around an LLM call."""

    provider: str
    model_name: str
    latency_ms: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


def extract_token_usage(message: BaseMessage | Any) -> TokenUsage:
    """Extract normalized token usage from a LangChain AIMessage when available."""
    usage_meta = getattr(message, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        inp = int(usage_meta.get("input_tokens", 0) or 0)
        out = int(usage_meta.get("output_tokens", 0) or 0)
        total = int(usage_meta.get("total_tokens", inp + out) or (inp + out))
        return TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=total)

    response_meta = getattr(message, "response_metadata", None)
    if isinstance(response_meta, dict):
        token_usage = response_meta.get("token_usage") or response_meta.get("usage") or {}
        if isinstance(token_usage, dict):
            inp = int(
                token_usage.get("prompt_tokens", token_usage.get("input_tokens", 0)) or 0
            )
            out = int(
                token_usage.get("completion_tokens", token_usage.get("output_tokens", 0)) or 0
            )
            total = int(token_usage.get("total_tokens", inp + out) or (inp + out))
            return TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=total)
    return TokenUsage()


def create_chat_model(
    *,
    provider: str,
    model_name: str,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    timeout_seconds: float = 60.0,
    extra_kwargs: dict[str, Any] | None = None,
) -> BaseChatModel:
    """Instantiate a LangChain chat model from environment configuration."""
    normalized = provider.strip().lower()
    if normalized not in _PROVIDER_MAP:
        raise LLMProviderError(
            f"Unsupported model provider '{provider}'. Supported: {sorted(_PROVIDER_MAP)}",
            retryable=False,
        )

    module_name, class_name, env_key = _PROVIDER_MAP[normalized]
    if env_key and not os.getenv(env_key):
        raise LLMProviderError(
            f"Missing required environment variable {env_key} for provider '{normalized}'",
            retryable=False,
        )

    try:
        module = importlib.import_module(module_name)
        model_cls = getattr(module, class_name)
    except ImportError as exc:
        raise LLMProviderError(
            f"Provider package '{module_name}' is not installed. "
            f"Install it to use provider '{normalized}'.",
            retryable=False,
            cause=exc,
        ) from exc

    kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": temperature,
        "timeout": timeout_seconds,
    }
    if normalized == "anthropic":
        kwargs["max_tokens"] = max_tokens
    elif normalized == "ollama":
        kwargs["num_predict"] = max_tokens
        kwargs.pop("timeout", None)
    else:
        kwargs["max_tokens"] = max_tokens

    if extra_kwargs:
        kwargs.update(extra_kwargs)

    return model_cls(**kwargs)  # type: ignore[no-any-return]


def create_chat_model_from_settings(settings: AgentFlowSettings) -> BaseChatModel:
    """Create a provider-independent chat model from `AgentFlowSettings`."""
    return create_chat_model(
        provider=settings.model_provider,
        model_name=settings.model_name,
        temperature=settings.model_temperature,
        max_tokens=settings.model_max_tokens,
        timeout_seconds=settings.model_timeout_seconds,
    )


async def invoke_structured_model(
    model: BaseChatModel,
    messages: list[BaseMessage],
    schema: type[SchemaT],
    *,
    provider_label: str = "custom",
    model_label: str = "unknown",
) -> tuple[SchemaT, LLMCallMetadata]:
    """Invoke a LangChain chat model and validate output against a Pydantic schema."""
    start = time.perf_counter()
    try:
        structured_runnable = model.with_structured_output(schema, include_raw=True)
        raw_result = await structured_runnable.ainvoke(messages)
    except NotImplementedError:
        raw_result = None
    except Exception as exc:
        raise LLMProviderError(
            f"LLM invocation failed: {exc}",
            cause=exc,
        ) from exc

    latency_ms = (time.perf_counter() - start) * 1000.0

    if isinstance(raw_result, dict) and "parsed" in raw_result:
        parsing_error = raw_result.get("parsing_error")
        parsed = raw_result.get("parsed")
        raw_msg = raw_result.get("raw")
        if parsing_error is not None or parsed is None:
            raise InvalidAgentOutputError(
                f"Structured output validation failed for {schema.__name__}: {parsing_error}"
            )
        if not isinstance(parsed, schema):
            parsed = schema.model_validate(parsed)
        usage = extract_token_usage(raw_msg)
        meta = LLMCallMetadata(
            provider=provider_label,
            model_name=model_label,
            latency_ms=latency_ms,
            token_usage=usage,
        )
        _logger.debug(
            "llm_structured_call_completed",
            schema=schema.__name__,
            latency_ms=round(latency_ms, 2),
            total_tokens=usage.total_tokens,
        )
        return parsed, meta

    # Fallback path for chat models or test doubles without `with_structured_output`
    start_fallback = time.perf_counter()
    try:
        response = await model.ainvoke(messages)
    except Exception as exc:
        raise LLMProviderError(f"LLM invocation failed: {exc}", cause=exc) from exc
    latency_ms = (time.perf_counter() - start_fallback) * 1000.0

    if not isinstance(response, AIMessage):
        content = getattr(response, "content", str(response))
    else:
        content = response.content if isinstance(response.content, str) else str(response.content)

    try:
        cleaned = _strip_markdown_fences(content)
        parsed_obj = schema.model_validate_json(cleaned)
    except Exception as exc:
        raise InvalidAgentOutputError(
            f"Failed to parse model response into {schema.__name__}: {exc}",
            cause=exc,
        ) from exc

    usage = extract_token_usage(response)
    meta = LLMCallMetadata(
        provider=provider_label,
        model_name=model_label,
        latency_ms=latency_ms,
        token_usage=usage,
    )
    return parsed_obj, meta


def _strip_markdown_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text

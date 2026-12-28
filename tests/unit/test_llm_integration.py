"""Unit tests for provider-independent LLM integration and token extraction."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel

from agentflow.config import AgentFlowSettings
from agentflow.exceptions import InvalidAgentOutputError, LLMProviderError
from agentflow.integrations import (
    create_chat_model,
    create_chat_model_from_settings,
    extract_token_usage,
    invoke_structured_model,
)


class _SampleSchema(BaseModel):
    answer: str
    score: float


class _StubChatModel(BaseChatModel):
    """Deterministic local LangChain chat model double for unit testing."""

    responses: list[str]
    raise_error: bool = False

    @property
    def _llm_type(self) -> str:
        return "stub-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.raise_error:
            raise RuntimeError("Simulated provider outage")
        text = self.responses.pop(0)
        msg = AIMessage(
            content=text,
            usage_metadata={"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.unit
def test_create_chat_model_rejects_unknown_provider() -> None:
    with pytest.raises(LLMProviderError, match="Unsupported model provider"):
        create_chat_model(provider="unknown_xyz", model_name="m")


@pytest.mark.unit
def test_create_chat_model_requires_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = AgentFlowSettings(_env_file=None, model_provider="openai")
    with pytest.raises(LLMProviderError, match="OPENAI_API_KEY"):
        create_chat_model_from_settings(settings)


@pytest.mark.unit
def test_extract_token_usage_from_usage_metadata_and_response_metadata() -> None:
    msg1 = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    )
    usage1 = extract_token_usage(msg1)
    assert usage1.input_tokens == 10
    assert usage1.output_tokens == 5
    assert usage1.total_tokens == 15

    msg2 = AIMessage(
        content="ok",
        response_metadata={"token_usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    )
    usage2 = extract_token_usage(msg2)
    assert usage2.total_tokens == 10


@pytest.mark.unit
async def test_invoke_structured_model_fallback_and_fence_stripping() -> None:
    payload = json.dumps({"answer": "done", "score": 0.95})
    model = _StubChatModel(responses=[f"```json\n{payload}\n```"])
    parsed, meta = await invoke_structured_model(model, [], _SampleSchema)
    assert parsed.answer == "done"
    assert parsed.score == 0.95
    assert meta.token_usage.total_tokens == 20


@pytest.mark.unit
async def test_invoke_structured_model_raises_invalid_output_and_provider_error() -> None:
    bad_model = _StubChatModel(responses=["not-json"])
    with pytest.raises(InvalidAgentOutputError):
        await invoke_structured_model(bad_model, [], _SampleSchema)

    failing_model = _StubChatModel(responses=[], raise_error=True)
    with pytest.raises(LLMProviderError):
        await invoke_structured_model(failing_model, [], _SampleSchema)

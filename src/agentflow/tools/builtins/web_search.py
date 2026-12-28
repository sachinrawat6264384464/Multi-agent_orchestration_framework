"""Pluggable WebSearchTool interface with non-fabricating backend protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agentflow.tools.base import BaseTool


class SearchHit(BaseModel):
    """Single verified search result item."""

    title: str
    url: str
    snippet: str = ""


@runtime_checkable
class SearchBackend(Protocol):
    """Protocol for pluggable web search providers (Tavily, Serper, custom, etc.)."""

    async def search(self, query: str, *, max_results: int = 5) -> list[SearchHit]:
        """Execute a search query and return verified hits."""


class NullSearchBackend:
    """Default safe backend when no external search provider is configured."""

    async def search(self, query: str, *, max_results: int = 5) -> list[SearchHit]:
        return []


class StaticSearchBackend:
    """Deterministic in-memory search backend for offline testing and demos."""

    def __init__(self, corpus: list[SearchHit]) -> None:
        self._corpus = corpus

    async def search(self, query: str, *, max_results: int = 5) -> list[SearchHit]:
        terms = [t.lower() for t in query.split() if t.strip()]
        matched = [
            hit
            for hit in self._corpus
            if any(
                term in hit.title.lower() or term in hit.snippet.lower()
                for term in terms
            )
        ]
        return matched[:max_results]


class WebSearchInput(BaseModel):
    """Input schema for WebSearchTool."""

    query: str = Field(min_length=1, max_length=512)
    max_results: int = Field(default=5, ge=1, le=20)


class WebSearchOutput(BaseModel):
    """Output schema for WebSearchTool."""

    query: str
    provider_configured: bool
    hits: list[SearchHit] = Field(default_factory=list)


class WebSearchTool(BaseTool[WebSearchInput, WebSearchOutput]):
    """Pluggable search tool that never fabricates search results."""

    name = "web_search"
    description = "Search external sources through a configured SearchBackend."
    input_schema = WebSearchInput
    output_schema = WebSearchOutput
    timeout_seconds = 20.0
    max_retries = 2
    allowed_roles = ("researcher",)

    def __init__(self, backend: SearchBackend | None = None) -> None:
        self._backend: SearchBackend = backend or NullSearchBackend()

    async def run(self, validated_input: WebSearchInput) -> WebSearchOutput:
        hits = await self._backend.search(
            validated_input.query,
            max_results=validated_input.max_results,
        )
        return WebSearchOutput(
            query=validated_input.query,
            provider_configured=not isinstance(self._backend, NullSearchBackend),
            hits=hits,
        )

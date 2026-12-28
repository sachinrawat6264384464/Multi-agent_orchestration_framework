"""DocumentReaderTool for chunking and inspecting supplied text documents."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agentflow.security import sanitize_untrusted_text
from agentflow.tools.base import BaseTool


class DocumentReaderInput(BaseModel):
    """Input schema for DocumentReaderTool."""

    content: str = Field(min_length=1)
    chunk_size: int = Field(default=1000, ge=100, le=10_000)
    max_chunks: int = Field(default=10, ge=1, le=100)


class DocumentReaderOutput(BaseModel):
    """Output schema for DocumentReaderTool."""

    total_characters: int
    chunk_count: int
    chunks: list[str]


class DocumentReaderTool(BaseTool[DocumentReaderInput, DocumentReaderOutput]):
    """Sanitizes and splits supplied documents into bounded text chunks."""

    name = "document_reader"
    description = "Parse, sanitize, and chunk supplied document text for analysis."
    input_schema = DocumentReaderInput
    output_schema = DocumentReaderOutput
    timeout_seconds = 10.0
    max_retries = 0
    allowed_roles = ("researcher", "developer", "reviewer")

    async def run(self, validated_input: DocumentReaderInput) -> DocumentReaderOutput:
        sanitized = sanitize_untrusted_text(validated_input.content)
        size = validated_input.chunk_size
        chunks = [
            sanitized[i : i + size]
            for i in range(0, len(sanitized), size)
        ][: validated_input.max_chunks]
        return DocumentReaderOutput(
            total_characters=len(sanitized),
            chunk_count=len(chunks),
            chunks=chunks,
        )

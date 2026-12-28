"""Sandboxed FileReaderTool with path traversal protection."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from agentflow.exceptions import ToolExecutionError, ToolPermissionError
from agentflow.security import sanitize_untrusted_text
from agentflow.tools.base import BaseTool


class FileReaderInput(BaseModel):
    """Input schema for FileReaderTool."""

    path: str = Field(min_length=1, max_length=512)
    max_bytes: int = Field(default=65_536, ge=1, le=524_288)


class FileReaderOutput(BaseModel):
    """Output schema for FileReaderTool."""

    path: str
    size_bytes: int
    truncated: bool
    content: str


class FileReaderTool(BaseTool[FileReaderInput, FileReaderOutput]):
    """Reads text files strictly within a configured root directory."""

    name = "file_reader"
    description = "Read UTF-8 files inside an allowed sandbox directory."
    input_schema = FileReaderInput
    output_schema = FileReaderOutput
    timeout_seconds = 10.0
    max_retries = 0
    allowed_roles = ("researcher", "developer", "reviewer")

    def __init__(self, allowed_root: Path | str | None = None) -> None:
        self._root = Path(allowed_root or Path.cwd()).resolve()

    async def run(self, validated_input: FileReaderInput) -> FileReaderOutput:
        candidate = (self._root / validated_input.path).resolve()
        if not candidate.is_relative_to(self._root):
            raise ToolPermissionError(
                f"Access denied: path '{validated_input.path}' escapes allowed root."
            )
        if not candidate.exists() or not candidate.is_file():
            raise ToolExecutionError(
                f"File not found: '{validated_input.path}'",
                retryable=False,
            )

        raw = candidate.read_bytes()
        truncated = len(raw) > validated_input.max_bytes
        sliced = raw[: validated_input.max_bytes]
        text = sanitize_untrusted_text(sliced.decode("utf-8", errors="replace"))
        return FileReaderOutput(
            path=str(candidate.relative_to(self._root)),
            size_bytes=len(raw),
            truncated=truncated,
            content=text,
        )

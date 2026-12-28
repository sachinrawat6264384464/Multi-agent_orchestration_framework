"""PythonAnalysisTool with safe AST inspection and disabled-by-default execution."""

from __future__ import annotations

import ast

from pydantic import BaseModel, Field

from agentflow.exceptions import ToolPermissionError
from agentflow.tools.base import BaseTool

_RISKY_CALLS = frozenset({"eval", "exec", "compile", "__import__", "system", "popen"})


class PythonAnalysisInput(BaseModel):
    """Input schema for PythonAnalysisTool."""

    code: str = Field(min_length=1, max_length=32_000)
    execute: bool = False


class PythonAnalysisOutput(BaseModel):
    """Output schema for PythonAnalysisTool."""

    syntax_valid: bool
    syntax_error: str | None = None
    imports: list[str] = Field(default_factory=list)
    functions: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    risky_calls: list[str] = Field(default_factory=list)
    executed: bool = False


class PythonAnalysisTool(BaseTool[PythonAnalysisInput, PythonAnalysisOutput]):
    """Analyzes Python source statically; execution adapter is disabled by default."""

    name = "python_analysis"
    description = (
        "Statically analyze Python code structure and risky calls. "
        "Execution is disabled by default."
    )
    input_schema = PythonAnalysisInput
    output_schema = PythonAnalysisOutput
    timeout_seconds = 10.0
    max_retries = 0
    requires_approval = False
    allowed_roles = ("developer", "reviewer")

    def __init__(self, *, allow_execution: bool = False) -> None:
        self._allow_execution = allow_execution

    async def run(self, validated_input: PythonAnalysisInput) -> PythonAnalysisOutput:
        if validated_input.execute and not self._allow_execution:
            raise ToolPermissionError(
                "Python code execution is disabled by security policy."
            )

        try:
            tree = ast.parse(validated_input.code)
        except SyntaxError as exc:
            return PythonAnalysisOutput(
                syntax_valid=False,
                syntax_error=f"Line {exc.lineno}: {exc.msg}",
            )

        imports: list[str] = []
        functions: list[str] = []
        classes: list[str] = []
        risky: list[str] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(node.name)
            elif isinstance(node, ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, ast.Call):
                call_name = _extract_call_name(node.func)
                if call_name in _RISKY_CALLS:
                    risky.append(call_name)

        return PythonAnalysisOutput(
            syntax_valid=True,
            imports=sorted(set(imports)),
            functions=functions,
            classes=classes,
            risky_calls=sorted(set(risky)),
            executed=False,
        )


def _extract_call_name(func_node: ast.AST) -> str | None:
    if isinstance(func_node, ast.Name):
        return func_node.id
    if isinstance(func_node, ast.Attribute):
        return func_node.attr
    return None

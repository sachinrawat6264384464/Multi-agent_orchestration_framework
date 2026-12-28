"""Safe AST-based mathematical expression evaluator tool."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from pydantic import BaseModel, Field

from agentflow.exceptions import ValidationError
from agentflow.tools.base import BaseTool

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


class CalculatorInput(BaseModel):
    """Input schema for CalculatorTool."""

    expression: str = Field(min_length=1, max_length=256)


class CalculatorOutput(BaseModel):
    """Output schema for CalculatorTool."""

    expression: str
    result: float


class CalculatorTool(BaseTool[CalculatorInput, CalculatorOutput]):
    """Evaluates arithmetic expressions safely via Python's AST without `eval`."""

    name = "calculator"
    description = "Safely evaluate arithmetic and standard math expressions."
    input_schema = CalculatorInput
    output_schema = CalculatorOutput
    timeout_seconds = 5.0
    max_retries = 0
    allowed_roles = ("planner", "researcher", "developer", "reviewer")

    async def run(self, validated_input: CalculatorInput) -> CalculatorOutput:
        try:
            tree = ast.parse(validated_input.expression, mode="eval")
        except SyntaxError as exc:
            raise ValidationError(f"Invalid math expression: {exc}") from exc

        value = _eval_ast_node(tree.body)
        return CalculatorOutput(expression=validated_input.expression, result=float(value))


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValidationError("Exponent magnitude exceeds safe limit.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAFE_FUNCS
        and not node.keywords
    ):
        args = [_eval_ast_node(arg) for arg in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValidationError(f"Disallowed expression construct: {type(node).__name__}")

"""Exception classes and retry classification for AgentFlow."""

from __future__ import annotations

from typing import Any

from agentflow.exceptions.codes import ErrorCode


class AgentFlowError(Exception):
    """Base exception for all AgentFlow domain, orchestration, and API errors."""

    default_code: ErrorCode = ErrorCode.INTERNAL_ERROR
    default_public_message: str = "An unexpected error occurred."
    default_retryable: bool = False
    default_http_status: int = 500

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | None = None,
        public_message: str | None = None,
        retryable: bool | None = None,
        http_status: int | None = None,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.public_message = public_message or self.default_public_message
        self.retryable = self.default_retryable if retryable is None else retryable
        self.http_status = http_status or self.default_http_status
        self.details: dict[str, Any] = details or {}
        self.cause: BaseException | None = cause

    def to_dict(self, *, include_internal: bool = False) -> dict[str, Any]:
        """Serialize exception safely for logging or API responses."""
        payload: dict[str, Any] = {
            "error_code": str(self.code),
            "message": self.message if include_internal else self.public_message,
            "retryable": self.retryable,
        }
        if include_internal and self.details:
            payload["details"] = self.details
        return payload


class LLMProviderError(AgentFlowError):
    """Raised when an external LLM provider call fails."""

    default_code = ErrorCode.LLM_PROVIDER_ERROR
    default_public_message = "Upstream model provider request failed."
    default_retryable = True
    default_http_status = 502


class InvalidAgentOutputError(AgentFlowError):
    """Raised when an agent produces unparseable or schema-invalid output."""

    default_code = ErrorCode.INVALID_AGENT_OUTPUT
    default_public_message = "Agent returned invalid structured output."
    default_retryable = True
    default_http_status = 502


class InvalidPlanError(AgentFlowError):
    """Raised when the planner generates an invalid or cyclic execution plan."""

    default_code = ErrorCode.INVALID_PLAN
    default_public_message = "Generated execution plan failed validation."
    default_retryable = True
    default_http_status = 422


class PersistenceError(AgentFlowError):
    """Raised on database connectivity, transaction, or checkpoint errors."""

    default_code = ErrorCode.PERSISTENCE_ERROR
    default_public_message = "A persistence error occurred."
    default_retryable = True
    default_http_status = 503


class ToolExecutionError(AgentFlowError):
    """Raised when a tool invocation fails during execution."""

    default_code = ErrorCode.TOOL_EXECUTION_ERROR
    default_public_message = "Tool execution failed."
    default_retryable = True
    default_http_status = 500


class ToolPermissionError(AgentFlowError):
    """Raised when an agent attempts to use an unauthorized tool."""

    default_code = ErrorCode.TOOL_PERMISSION_DENIED
    default_public_message = "Agent is not authorized to invoke this tool."
    default_retryable = False
    default_http_status = 403


class ToolNotFoundError(AgentFlowError):
    """Raised when a requested tool is not registered."""

    default_code = ErrorCode.TOOL_NOT_FOUND
    default_public_message = "Requested tool is not registered."
    default_retryable = False
    default_http_status = 404


class AgentTimeoutError(AgentFlowError):
    """Raised when an individual agent execution exceeds its timeout."""

    default_code = ErrorCode.AGENT_TIMEOUT
    default_public_message = "Agent execution timed out."
    default_retryable = True
    default_http_status = 504


class WorkflowTimeoutError(AgentFlowError):
    """Raised when an entire workflow execution exceeds its timeout."""

    default_code = ErrorCode.WORKFLOW_TIMEOUT
    default_public_message = "Workflow execution timed out."
    default_retryable = False
    default_http_status = 504


class WorkflowExecutionError(AgentFlowError):
    """Raised on unrecoverable workflow execution errors."""

    default_code = ErrorCode.WORKFLOW_EXECUTION_ERROR
    default_public_message = "Workflow execution failed."
    default_retryable = False
    default_http_status = 500


class WorkflowCancelledError(AgentFlowError):
    """Raised when a workflow is cancelled gracefully."""

    default_code = ErrorCode.WORKFLOW_CANCELLED
    default_public_message = "Workflow was cancelled."
    default_retryable = False
    default_http_status = 409


class CommunicationError(AgentFlowError):
    """Raised when agent-to-agent message validation or delivery fails."""

    default_code = ErrorCode.COMMUNICATION_ERROR
    default_public_message = "Agent communication failed."
    default_retryable = False
    default_http_status = 500


class AuthenticationError(AgentFlowError):
    """Raised when authentication credentials are missing or invalid."""

    default_code = ErrorCode.AUTHENTICATION_ERROR
    default_public_message = "Authentication failed."
    default_retryable = False
    default_http_status = 401


class AuthorizationError(AgentFlowError):
    """Raised when a principal lacks permission for a resource or action."""

    default_code = ErrorCode.AUTHORIZATION_ERROR
    default_public_message = "You do not have permission to perform this action."
    default_retryable = False
    default_http_status = 403


class ApprovalRequiredError(AgentFlowError):
    """Raised when an operation is paused awaiting human approval."""

    default_code = ErrorCode.APPROVAL_REQUIRED
    default_public_message = "Human approval is required to continue."
    default_retryable = False
    default_http_status = 202


class ValidationError(AgentFlowError):
    """Raised on domain or input validation errors."""

    default_code = ErrorCode.VALIDATION_ERROR
    default_public_message = "Request validation failed."
    default_retryable = False
    default_http_status = 422


class RateLimitError(AgentFlowError):
    """Raised when API or execution rate limits are exceeded."""

    default_code = ErrorCode.RATE_LIMIT_EXCEEDED
    default_public_message = "Rate limit exceeded. Please retry later."
    default_retryable = True
    default_http_status = 429


class ConcurrencyConflictError(AgentFlowError):
    """Raised when two workers attempt to claim or mutate the same task concurrently."""

    default_code = ErrorCode.CONCURRENCY_CONFLICT
    default_public_message = "Concurrent execution conflict detected."
    default_retryable = True
    default_http_status = 409


class NotFoundError(AgentFlowError):
    """Raised when a requested entity does not exist."""

    default_code = ErrorCode.NOT_FOUND
    default_public_message = "Requested resource was not found."
    default_retryable = False
    default_http_status = 404


def is_retryable_exception(exc: BaseException) -> bool:
    """Return True if an exception represents a transient, retryable failure."""
    if isinstance(exc, AgentFlowError):
        return exc.retryable
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))

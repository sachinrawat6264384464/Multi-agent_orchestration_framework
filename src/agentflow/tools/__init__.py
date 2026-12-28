"""Extensible tool system for AgentFlow."""

from agentflow.tools.base import BaseTool, ToolInvocationResult, ToolMetadata
from agentflow.tools.builtins import (
    CalculatorTool,
    DocumentReaderTool,
    DryRunGmailBackend,
    DryRunWhatsAppBackend,
    FileReaderTool,
    GmailBackend,
    GmailTool,
    NullSearchBackend,
    PythonAnalysisTool,
    SearchBackend,
    SearchHit,
    SMTPGmailBackend,
    StaticSearchBackend,
    WebSearchTool,
    WhatsAppBackend,
    WhatsAppCloudBackend,
    WhatsAppTool,
)
from agentflow.tools.registry import ToolRegistry

__all__ = [
    "BaseTool",
    "CalculatorTool",
    "DocumentReaderTool",
    "DryRunGmailBackend",
    "DryRunWhatsAppBackend",
    "FileReaderTool",
    "GmailBackend",
    "GmailTool",
    "NullSearchBackend",
    "PythonAnalysisTool",
    "SMTPGmailBackend",
    "SearchBackend",
    "SearchHit",
    "StaticSearchBackend",
    "ToolInvocationResult",
    "ToolMetadata",
    "ToolRegistry",
    "WebSearchTool",
    "WhatsAppBackend",
    "WhatsAppCloudBackend",
    "WhatsAppTool",
]

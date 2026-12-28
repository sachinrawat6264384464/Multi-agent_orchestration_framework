"""Pluggable GmailTool with safe dry-run default and optional SMTP backend."""

from __future__ import annotations

import asyncio
import os
import smtplib
import ssl
from email.message import EmailMessage
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agentflow.exceptions import ToolExecutionError
from agentflow.tools.base import BaseTool


@runtime_checkable
class GmailBackend(Protocol):
    """Protocol for pluggable Gmail/email delivery providers."""

    async def send_email(
        self,
        *,
        to: list[str],
        subject: str,
        body: str,
        cc: list[str] | None = None,
    ) -> dict[str, Any]:
        """Send an email and return delivery metadata."""


class DryRunGmailBackend:
    """Safe offline/default backend when no SMTP or Gmail credentials are set."""

    async def send_email(
        self,
        *,
        to: list[str],
        subject: str,
        body: str,
        cc: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "delivered": False,
            "mode": "dry_run",
            "to": to,
            "cc": cc or [],
            "subject": subject,
            "preview_length": len(body),
        }


class SMTPGmailBackend:
    """SMTP/SSL Gmail delivery backend driven strictly by environment variables."""

    def __init__(
        self,
        *,
        sender_email: str | None = None,
        app_password: str | None = None,
        smtp_host: str | None = None,
        smtp_port: int | None = None,
    ) -> None:
        self._sender = sender_email or os.getenv("AGENTFLOW_GMAIL_ADDRESS", "")
        self._password = app_password or os.getenv("AGENTFLOW_GMAIL_APP_PASSWORD", "")
        self._host = smtp_host or os.getenv("AGENTFLOW_GMAIL_SMTP_HOST", "smtp.gmail.com")
        self._port = smtp_port or int(os.getenv("AGENTFLOW_GMAIL_SMTP_PORT", "465"))

    async def send_email(
        self,
        *,
        to: list[str],
        subject: str,
        body: str,
        cc: list[str] | None = None,
    ) -> dict[str, Any]:
        if not self._sender or not self._password:
            raise ToolExecutionError(
                "Gmail SMTP credentials (AGENTFLOW_GMAIL_ADDRESS / "
                "AGENTFLOW_GMAIL_APP_PASSWORD) are not configured.",
                retryable=False,
            )

        msg = EmailMessage()
        msg["From"] = self._sender
        msg["To"] = ", ".join(to)
        if cc:
            msg["Cc"] = ", ".join(cc)
        msg["Subject"] = subject
        msg.set_content(body)

        def _send_sync() -> None:
            ctx = ssl.create_default_context()
            with smtplib.SMTP_SSL(self._host, self._port, context=ctx, timeout=20) as smtp:
                smtp.login(self._sender, self._password)
                smtp.send_message(msg)

        try:
            await asyncio.to_thread(_send_sync)
        except Exception as exc:
            raise ToolExecutionError(
                f"Gmail SMTP send failed: {exc}", retryable=True, cause=exc
            ) from exc

        return {
            "delivered": True,
            "mode": "smtp",
            "to": to,
            "cc": cc or [],
            "subject": subject,
        }


class GmailSendInput(BaseModel):
    """Input schema for GmailTool."""

    to: list[str] = Field(min_length=1)
    subject: str = Field(min_length=1, max_length=256)
    body: str = Field(min_length=1, max_length=32_000)
    cc: list[str] = Field(default_factory=list)


class GmailSendOutput(BaseModel):
    """Output schema for GmailTool."""

    delivered: bool
    mode: str
    to: list[str]
    cc: list[str] = Field(default_factory=list)
    subject: str


class GmailTool(BaseTool[GmailSendInput, GmailSendOutput]):
    """Permission-gated Gmail sending tool requiring human approval by default."""

    name = "gmail_send"
    description = "Send an email through a configured GmailBackend (requires human approval)."
    input_schema = GmailSendInput
    output_schema = GmailSendOutput
    timeout_seconds = 30.0
    max_retries = 1
    requires_approval = True
    allowed_roles = ("gmail", "dispatcher", "custom")

    def __init__(self, backend: GmailBackend | None = None) -> None:
        if backend is not None:
            self._backend = backend
        elif os.getenv("AGENTFLOW_GMAIL_ADDRESS") and os.getenv("AGENTFLOW_GMAIL_APP_PASSWORD"):
            self._backend = SMTPGmailBackend()
        else:
            self._backend = DryRunGmailBackend()

    async def run(self, validated_input: GmailSendInput) -> GmailSendOutput:
        result = await self._backend.send_email(
            to=validated_input.to,
            subject=validated_input.subject,
            body=validated_input.body,
            cc=validated_input.cc,
        )
        return GmailSendOutput(
            delivered=bool(result.get("delivered", False)),
            mode=str(result.get("mode", "dry_run")),
            to=list(result.get("to", validated_input.to)),
            cc=list(result.get("cc", validated_input.cc)),
            subject=str(result.get("subject", validated_input.subject)),
        )

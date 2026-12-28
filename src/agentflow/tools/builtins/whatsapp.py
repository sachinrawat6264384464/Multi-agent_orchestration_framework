"""Pluggable WhatsAppTool with safe dry-run default and optional Cloud API backend."""

from __future__ import annotations

import os
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field

from agentflow.exceptions import ToolExecutionError
from agentflow.tools.base import BaseTool


@runtime_checkable
class WhatsAppBackend(Protocol):
    """Protocol for pluggable WhatsApp delivery providers."""

    async def send_message(
        self,
        *,
        to_phone: str,
        message: str,
        template_name: str | None = None,
    ) -> dict[str, Any]:
        """Send a WhatsApp message and return delivery metadata."""


class DryRunWhatsAppBackend:
    """Safe offline/default backend when no WhatsApp Cloud API credentials are set."""

    async def send_message(
        self,
        *,
        to_phone: str,
        message: str,
        template_name: str | None = None,
    ) -> dict[str, Any]:
        return {
            "delivered": False,
            "mode": "dry_run",
            "to_phone": to_phone,
            "template_name": template_name,
            "preview_length": len(message),
        }


class WhatsAppCloudBackend:
    """Meta WhatsApp Cloud API backend driven by environment variables."""

    def __init__(
        self,
        *,
        access_token: str | None = None,
        phone_number_id: str | None = None,
        api_version: str = "v20.0",
    ) -> None:
        self._token = access_token or os.getenv("AGENTFLOW_WHATSAPP_TOKEN", "")
        self._phone_id = phone_number_id or os.getenv("AGENTFLOW_WHATSAPP_PHONE_ID", "")
        self._api_version = api_version

    async def send_message(
        self,
        *,
        to_phone: str,
        message: str,
        template_name: str | None = None,
    ) -> dict[str, Any]:
        if not self._token or not self._phone_id:
            raise ToolExecutionError(
                "WhatsApp credentials (AGENTFLOW_WHATSAPP_TOKEN / "
                "AGENTFLOW_WHATSAPP_PHONE_ID) are not configured.",
                retryable=False,
            )

        url = f"https://graph.facebook.com/{self._api_version}/{self._phone_id}/messages"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "messaging_product": "whatsapp",
            "to": to_phone,
        }
        if template_name:
            payload["type"] = "template"
            payload["template"] = {"name": template_name, "language": {"code": "en_US"}}
        else:
            payload["type"] = "text"
            payload["text"] = {"body": message}

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
        except httpx.HTTPError as exc:
            raise ToolExecutionError(
                f"WhatsApp Cloud API request failed: {exc}",
                retryable=True,
                cause=exc,
            ) from exc

        msg_id = None
        messages = body.get("messages") if isinstance(body, dict) else None
        if isinstance(messages, list) and messages:
            msg_id = messages[0].get("id")

        return {
            "delivered": True,
            "mode": "cloud_api",
            "to_phone": to_phone,
            "template_name": template_name,
            "provider_message_id": msg_id,
        }


class WhatsAppSendInput(BaseModel):
    """Input schema for WhatsAppTool."""

    to_phone: str = Field(min_length=5, max_length=32)
    message: str = Field(min_length=1, max_length=4096)
    template_name: str | None = Field(default=None, max_length=128)


class WhatsAppSendOutput(BaseModel):
    """Output schema for WhatsAppTool."""

    delivered: bool
    mode: str
    to_phone: str
    template_name: str | None = None
    provider_message_id: str | None = None


class WhatsAppTool(BaseTool[WhatsAppSendInput, WhatsAppSendOutput]):
    """Permission-gated WhatsApp messaging tool requiring human approval by default."""

    name = "whatsapp_send"
    description = (
        "Send a WhatsApp message through a configured WhatsAppBackend (requires human approval)."
    )
    input_schema = WhatsAppSendInput
    output_schema = WhatsAppSendOutput
    timeout_seconds = 30.0
    max_retries = 1
    requires_approval = True
    allowed_roles = ("whatsapp", "dispatcher", "custom")

    def __init__(self, backend: WhatsAppBackend | None = None) -> None:
        if backend is not None:
            self._backend = backend
        elif os.getenv("AGENTFLOW_WHATSAPP_TOKEN") and os.getenv("AGENTFLOW_WHATSAPP_PHONE_ID"):
            self._backend = WhatsAppCloudBackend()
        else:
            self._backend = DryRunWhatsAppBackend()

    async def run(self, validated_input: WhatsAppSendInput) -> WhatsAppSendOutput:
        result = await self._backend.send_message(
            to_phone=validated_input.to_phone,
            message=validated_input.message,
            template_name=validated_input.template_name,
        )
        return WhatsAppSendOutput(
            delivered=bool(result.get("delivered", False)),
            mode=str(result.get("mode", "dry_run")),
            to_phone=str(result.get("to_phone", validated_input.to_phone)),
            template_name=result.get("template_name"),
            provider_message_id=result.get("provider_message_id"),
        )

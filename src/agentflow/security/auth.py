"""Authentication (Argon2 + JWT) and RBAC/IDOR authorization helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import UUID

import jwt
from argon2 import PasswordHasher as Argon2Hasher
from argon2.exceptions import VerifyMismatchError
from pydantic import BaseModel

from agentflow.exceptions import AuthenticationError, AuthorizationError

if TYPE_CHECKING:
    from agentflow.config import AgentFlowSettings


class UserRole(StrEnum):
    """Supported RBAC user roles."""

    ADMIN = "admin"
    OPERATOR = "operator"
    USER = "user"
    VIEWER = "viewer"


class AuthenticatedPrincipal(BaseModel):
    """Authenticated caller identity extracted from a verified JWT."""

    user_id: UUID
    username: str
    role: UserRole


class PasswordManager:
    """Argon2id password hashing and verification."""

    def __init__(self) -> None:
        self._hasher = Argon2Hasher()

    def hash_password(self, plain_password: str) -> str:
        """Hash a plaintext password using Argon2."""
        return str(self._hasher.hash(plain_password))

    def verify_password(self, plain_password: str, password_hash: str) -> bool:
        """Verify a plaintext password against a stored Argon2 hash."""
        try:
            return bool(self._hasher.verify(password_hash, plain_password))
        except VerifyMismatchError:
            return False


class TokenService:
    """JWT issuance and verification service."""

    def __init__(self, settings: AgentFlowSettings) -> None:
        self._secret = settings.jwt_secret_key.get_secret_value()
        self._algorithm = settings.jwt_algorithm
        self._expire_minutes = settings.access_token_expire_minutes

    def create_access_token(
        self,
        *,
        user_id: UUID,
        username: str,
        role: UserRole | str,
    ) -> str:
        """Create a signed JWT access token."""
        now = datetime.now(UTC)
        payload = {
            "sub": str(user_id),
            "username": username,
            "role": str(role),
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=self._expire_minutes)).timestamp()),
        }
        return str(jwt.encode(payload, self._secret, algorithm=self._algorithm))

    def decode_access_token(self, token: str) -> AuthenticatedPrincipal:
        """Decode and validate a JWT access token into an `AuthenticatedPrincipal`."""
        try:
            payload = jwt.decode(token, self._secret, algorithms=[self._algorithm])
            return AuthenticatedPrincipal(
                user_id=UUID(str(payload["sub"])),
                username=str(payload["username"]),
                role=UserRole(str(payload["role"])),
            )
        except Exception as exc:
            raise AuthenticationError(
                "Invalid or expired access token.",
                cause=exc,
            ) from exc


def ensure_workflow_access(
    principal: AuthenticatedPrincipal,
    workflow_owner_id: UUID | None,
) -> None:
    """Prevent IDOR by verifying workflow ownership or admin privilege."""
    if principal.role == UserRole.ADMIN:
        return
    if workflow_owner_id is None or workflow_owner_id != principal.user_id:
        raise AuthorizationError("You do not have access to this workflow.")

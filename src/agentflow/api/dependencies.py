"""FastAPI dependency injection container, database session, and auth dependencies."""

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from agentflow.config import AgentFlowSettings
from agentflow.database import DatabaseManager
from agentflow.exceptions import AuthenticationError, AuthorizationError
from agentflow.orchestration import AgentFlow
from agentflow.security import (
    AuthenticatedPrincipal,
    PasswordManager,
    TokenService,
    UserRole,
)

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class AppContainer:
    """Holds shared application-scoped services initialized during app lifespan."""

    settings: AgentFlowSettings
    db: DatabaseManager
    framework: AgentFlow
    password_manager: PasswordManager
    token_service: TokenService


def get_container(request: Request) -> AppContainer:
    """Retrieve the `AppContainer` attached to `app.state`."""
    container: AppContainer = request.app.state.container
    return container


async def get_db_session(
    container: AppContainer = Depends(get_container),
) -> AsyncIterator[AsyncSession]:
    """Yield a transactional SQLAlchemy `AsyncSession` per request."""
    async with container.db.session() as session:
        yield session


async def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    container: AppContainer = Depends(get_container),
) -> AuthenticatedPrincipal:
    """Extract and validate the Bearer JWT from the Authorization header."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Missing bearer authentication token.")
    return container.token_service.decode_access_token(credentials.credentials)


def require_roles(
    *allowed_roles: UserRole,
) -> Callable[[AuthenticatedPrincipal], AuthenticatedPrincipal]:
    """Dependency factory enforcing RBAC roles."""

    def _checker(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> AuthenticatedPrincipal:
        if principal.role not in allowed_roles:
            raise AuthorizationError(
                f"Role '{principal.role.value}' is not authorized for this endpoint."
            )
        return principal

    return _checker

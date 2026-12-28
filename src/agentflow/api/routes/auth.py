"""Authentication endpoints (`/api/v1/auth`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, status

from agentflow.api.dependencies import (
    AppContainer,
    get_container,
    get_current_principal,
    get_db_session,
)
from agentflow.api.schemas import LoginRequest, RegisterRequest, TokenResponse, UserResponse
from agentflow.database import UserRepository
from agentflow.exceptions import AuthenticationError, ConcurrencyConflictError
from agentflow.security import AuthenticatedPrincipal, UserRole

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register_user(
    payload: RegisterRequest,
    session: AsyncSession = Depends(get_db_session),
    container: AppContainer = Depends(get_container),
) -> UserResponse:
    """Register a new API user with an Argon2-hashed password."""
    repo = UserRepository(session)
    if await repo.get_by_username(payload.username) is not None:
        raise ConcurrencyConflictError("Username already exists.")

    password_hash = container.password_manager.hash_password(payload.password)
    user = await repo.create(
        username=payload.username,
        email=payload.email,
        password_hash=password_hash,
        role=payload.role.value,
    )
    return UserResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        role=UserRole(user.role),
        is_active=user.is_active,
    )


@router.post("/login", response_model=TokenResponse)
async def login_user(
    payload: LoginRequest,
    session: AsyncSession = Depends(get_db_session),
    container: AppContainer = Depends(get_container),
) -> TokenResponse:
    """Authenticate credentials and issue a signed JWT access token."""
    repo = UserRepository(session)
    user = await repo.get_by_username(payload.username)
    if user is None or not user.is_active:
        raise AuthenticationError("Invalid username or password.")
    if not container.password_manager.verify_password(payload.password, user.password_hash):
        raise AuthenticationError("Invalid username or password.")

    token = container.token_service.create_access_token(
        user_id=user.id,
        username=user.username,
        role=user.role,
    )
    return TokenResponse(access_token=token)


@router.get("/me", response_model=UserResponse)
async def get_me(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    session: AsyncSession = Depends(get_db_session),
) -> UserResponse:
    """Return the authenticated user's profile."""
    repo = UserRepository(session)
    user = await repo.get_by_id(principal.user_id)
    if user is None:
        raise AuthenticationError("User account not found.")
    return UserResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        role=UserRole(user.role),
        is_active=user.is_active,
    )

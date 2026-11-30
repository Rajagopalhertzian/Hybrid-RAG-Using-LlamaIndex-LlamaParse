"""Shared FastAPI dependencies for authentication, engine access, and rate limiting."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

from src.cache.cache_manager import CacheManager
from src.core.ingestion import IngestionPipeline
from src.core.query_engine import RAGQueryEngine
from src.observability.logging_config import request_id_ctx, tenant_id_ctx
from src.security.auth import UserManager, verify_token
from src.security.guardrails import InputSanitizer, OutputGuardrail

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")


class User(BaseModel):
    """Authenticated user context injected into route handlers."""

    user_id: str
    username: str
    tenant_id: str
    roles: list[str] = ["user"]
    is_active: bool = True


class Token(BaseModel):
    """OAuth2 bearer token response payload."""

    access_token: str
    token_type: str = "bearer"
    tenant_id: str
    username: str


@lru_cache
def get_user_manager() -> UserManager:
    """Return singleton UserManager."""
    return UserManager()


@lru_cache
def get_query_engine() -> RAGQueryEngine:
    """Return singleton RAGQueryEngine."""
    return RAGQueryEngine()


@lru_cache
def get_ingestion_pipeline() -> IngestionPipeline:
    """Return singleton IngestionPipeline."""
    return IngestionPipeline()


@lru_cache
def get_cache_manager() -> CacheManager:
    """Return singleton CacheManager (Redis with in-memory fallback)."""
    return CacheManager()


@lru_cache
def get_input_sanitizer() -> InputSanitizer:
    """Return singleton InputSanitizer."""
    return InputSanitizer()


@lru_cache
def get_output_guardrail() -> OutputGuardrail:
    """Return singleton OutputGuardrail."""
    return OutputGuardrail()


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    user_manager: UserManager = Depends(get_user_manager),
) -> User:
    """Validate JWT bearer token and return the active User."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = verify_token(token)
        username: str | None = payload.get("sub")
        if not username:
            raise credentials_exception
    except ValueError as exc:
        raise credentials_exception from exc

    record = user_manager.get_user_by_username(username)
    if record is None or not record.is_active:
        raise credentials_exception

    tenant_id_ctx.set(record.tenant_id)
    return User(
        user_id=record.user_id,
        username=record.username,
        tenant_id=record.tenant_id,
        roles=record.roles,
        is_active=record.is_active,
    )


def verify_tenant_access(user: User, requested_tenant_id: str | None) -> str:
    """Ensure the authenticated user can access the requested tenant scope."""
    if not requested_tenant_id:
        return user.tenant_id
    if requested_tenant_id != user.tenant_id and "admin" not in user.roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Forbidden: no access to tenant '{requested_tenant_id}'",
        )
    return requested_tenant_id


def get_rate_limit_key(request: Request) -> str:
    """Extract client identifier for rate limiting."""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def get_request_id() -> str:
    """Return the current request ID from contextvars."""
    return request_id_ctx.get("-")

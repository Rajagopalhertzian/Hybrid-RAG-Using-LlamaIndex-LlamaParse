"""Authentication routes: registration and JWT token issuance."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

from src.api.dependencies import Token, User, get_current_user, get_user_manager
from src.security.auth import UserManager, create_access_token

router = APIRouter(prefix="/auth", tags=["Authentication"])


class RegisterRequest(BaseModel):
    """User registration request payload."""

    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    email: str | None = None


class RegisterResponse(BaseModel):
    """Registration confirmation response."""

    user_id: str
    username: str
    tenant_id: str
    message: str = "User registered successfully"


@router.post("/register", response_model=RegisterResponse, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    user_manager: UserManager = Depends(get_user_manager),
) -> RegisterResponse:
    """Register a new user account scoped to a tenant."""
    try:
        user = user_manager.create_user(
            username=payload.username,
            password=payload.password,
            tenant_id=payload.tenant_id,
            email=payload.email,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return RegisterResponse(
        user_id=user.user_id,
        username=user.username,
        tenant_id=user.tenant_id,
    )


@router.post("/token", response_model=Token)
async def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    user_manager: UserManager = Depends(get_user_manager),
) -> Token:
    """Authenticate credentials and issue a signed JWT access token."""
    user = user_manager.authenticate(form_data.username, form_data.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(
        data={
            "sub": user.username,
            "user_id": user.user_id,
            "tenant_id": user.tenant_id,
            "roles": user.roles,
        }
    )
    return Token(
        access_token=access_token,
        token_type="bearer",
        tenant_id=user.tenant_id,
        username=user.username,
    )


@router.get("/me", response_model=User)
async def read_current_user(current_user: User = Depends(get_current_user)) -> User:
    """Return the currently authenticated user profile."""
    return current_user

"""Authentication utilities for the RAG Document QA platform.

Provides JWT token creation / verification, password hashing with bcrypt,
and a simple file-backed ``UserManager`` for demo deployments.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import bcrypt
from jose import JWTError, jwt
from pydantic import BaseModel, Field

from src.core.config import get_settings
from src.observability.logging_config import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuration (override via environment variables / .env)
# ---------------------------------------------------------------------------
_settings = get_settings()
JWT_SECRET_KEY: str = _settings.JWT_SECRET_KEY or os.getenv(
    "JWT_SECRET_KEY", "CHANGE-ME-in-production-use-a-32-byte-random-hex"
)
JWT_ALGORITHM: str = _settings.JWT_ALGORITHM or os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRATION_MINUTES: int = int(
    os.getenv("JWT_EXPIRATION_MINUTES", str(_settings.ACCESS_TOKEN_EXPIRE_MINUTES))
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class UserRecord(BaseModel):
    """Persisted user record."""

    user_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    username: str
    email: str | None = None
    hashed_password: str
    tenant_id: str
    is_active: bool = True
    created_at: str = Field(default_factory=lambda: datetime.now(tz=timezone.utc).isoformat())
    roles: list[str] = Field(default_factory=lambda: ["user"])


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------


def create_access_token(
    data: dict[str, Any],
    *,
    expires_delta: timedelta | None = None,
) -> str:
    """Create a signed JWT access token.

    Parameters
    ----------
    data:
        Claims to encode (must include at least ``sub``).
    expires_delta:
        Custom expiration; defaults to ``JWT_EXPIRATION_MINUTES``.

    Returns
    -------
    str
        Encoded JWT string.
    """
    to_encode = data.copy()
    expire = datetime.now(tz=timezone.utc) + (
        expires_delta or timedelta(minutes=JWT_EXPIRATION_MINUTES)
    )
    to_encode.update({"exp": expire, "iat": datetime.now(tz=timezone.utc)})
    token = jwt.encode(to_encode, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    logger.debug("JWT created for subject=%s", data.get("sub"))
    return token


def verify_token(token: str) -> dict[str, Any]:
    """Verify and decode a JWT token.

    Returns
    -------
    dict
        Decoded claims on success.

    Raises
    ------
    ValueError
        If the token is invalid or expired.
    """
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
        )
        if "sub" not in payload:
            raise ValueError("Token missing 'sub' claim")
        return payload
    except JWTError as exc:
        logger.warning("JWT verification failed: %s", exc)
        raise ValueError(f"Invalid token: {exc}") from exc


# ---------------------------------------------------------------------------
# Password helpers
# ---------------------------------------------------------------------------


def hash_password(password: str) -> str:
    """Return a bcrypt hash of *password*."""
    secret = password.encode("utf-8")[:72]
    return bcrypt.hashpw(secret, bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Return ``True`` if *plain* matches the bcrypt *hashed* value."""
    secret = plain.encode("utf-8")[:72]
    return bcrypt.checkpw(secret, hashed.encode("utf-8"))


# ---------------------------------------------------------------------------
# UserManager – simple JSON file-backed store
# ---------------------------------------------------------------------------

_DEFAULT_STORE_PATH = Path(os.getenv("USER_STORE_PATH", "data/users.json"))


class UserManager:
    """Thread-safe CRUD manager for user records backed by a JSON file.

    Suitable for demos and small deployments.  For production, swap this
    with a proper database-backed implementation.
    """

    def __init__(self, store_path: Path | str | None = None) -> None:
        self._path = Path(store_path) if store_path else _DEFAULT_STORE_PATH
        self._lock = threading.Lock()
        self._ensure_store()

    # -- internal helpers ---------------------------------------------------

    def _ensure_store(self) -> None:
        """Create the store file if it does not exist."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.write_text("[]", encoding="utf-8")
            logger.info("Created empty user store at %s", self._path)

    def _load(self) -> list[dict[str, Any]]:
        with self._lock:
            raw = self._path.read_text(encoding="utf-8")
            return json.loads(raw) if raw.strip() else []

    def _save(self, records: list[dict[str, Any]]) -> None:
        with self._lock:
            self._path.write_text(
                json.dumps(records, indent=2, default=str),
                encoding="utf-8",
            )

    # -- public API ---------------------------------------------------------

    def create_user(
        self,
        username: str,
        password: str,
        tenant_id: str,
        email: str | None = None,
        roles: list[str] | None = None,
    ) -> UserRecord:
        """Register a new user.

        Raises
        ------
        ValueError
            If a user with the same username already exists.
        """
        records = self._load()
        if any(r["username"] == username for r in records):
            raise ValueError(f"User '{username}' already exists")

        user = UserRecord(
            username=username,
            hashed_password=hash_password(password),
            tenant_id=tenant_id,
            email=email,
            roles=roles or ["user"],
        )
        records.append(user.model_dump())
        self._save(records)
        logger.info("Created user %s (tenant=%s)", username, tenant_id)
        return user

    def get_user_by_username(self, username: str) -> UserRecord | None:
        """Look up a user by username."""
        for rec in self._load():
            if rec["username"] == username:
                return UserRecord(**rec)
        return None

    def get_user_by_id(self, user_id: str) -> UserRecord | None:
        """Look up a user by ID."""
        for rec in self._load():
            if rec["user_id"] == user_id:
                return UserRecord(**rec)
        return None

    def list_users(self, tenant_id: str | None = None) -> list[UserRecord]:
        """Return all users, optionally filtered by tenant."""
        records = self._load()
        if tenant_id:
            records = [r for r in records if r["tenant_id"] == tenant_id]
        return [UserRecord(**r) for r in records]

    def update_user(self, user_id: str, **fields: Any) -> UserRecord | None:
        """Update arbitrary fields on a user record."""
        records = self._load()
        for idx, rec in enumerate(records):
            if rec["user_id"] == user_id:
                rec.update(fields)
                records[idx] = rec
                self._save(records)
                logger.info("Updated user %s", user_id)
                return UserRecord(**rec)
        return None

    def delete_user(self, user_id: str) -> bool:
        """Delete a user by ID.  Returns ``True`` if found and deleted."""
        records = self._load()
        new_records = [r for r in records if r["user_id"] != user_id]
        if len(new_records) == len(records):
            return False
        self._save(new_records)
        logger.info("Deleted user %s", user_id)
        return True

    def authenticate(self, username: str, password: str) -> UserRecord | None:
        """Verify credentials and return the user if valid."""
        user = self.get_user_by_username(username)
        if user and verify_password(password, user.hashed_password):
            logger.info("Authenticated user %s", username)
            return user
        logger.warning("Failed authentication attempt for %s", username)
        return None

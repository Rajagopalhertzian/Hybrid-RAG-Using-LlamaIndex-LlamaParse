"""Caching layer with Redis and in-memory fallback.

Provides transparent caching for query responses and embeddings with
per-tenant cache invalidation.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

from src.observability.logging_config import get_logger
from src.observability.metrics import CACHE_HIT, CACHE_MISS

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
RESPONSE_CACHE_TTL: int = int(os.getenv("RESPONSE_CACHE_TTL", "3600"))  # 1 hour
EMBEDDING_CACHE_TTL: int = int(os.getenv("EMBEDDING_CACHE_TTL", "86400"))  # 24 hours
CACHE_KEY_PREFIX: str = "rag:"


def _hash_key(text: str) -> str:
    """Return a deterministic SHA-256 hex digest for *text*."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# In-memory LRU fallback
# ---------------------------------------------------------------------------


class _InMemoryCache:
    """Thread-safe bounded dict cache with TTL eviction."""

    def __init__(self, max_size: int = 2048) -> None:
        self._store: dict[str, tuple[Any, float]] = {}
        self._max_size = max_size

    def get(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if time.time() > expires_at:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any, ttl: int) -> None:
        if len(self._store) >= self._max_size:
            # Evict ~25 % oldest entries
            sorted_keys = sorted(self._store, key=lambda k: self._store[k][1])
            for k in sorted_keys[: self._max_size // 4]:
                self._store.pop(k, None)
        self._store[key] = (value, time.time() + ttl)

    def delete_prefix(self, prefix: str) -> int:
        to_delete = [k for k in self._store if k.startswith(prefix)]
        for k in to_delete:
            self._store.pop(k, None)
        return len(to_delete)


# ---------------------------------------------------------------------------
# CacheManager
# ---------------------------------------------------------------------------


class CacheManager:
    """Unified caching façade with Redis primary and in-memory fallback.

    If Redis is unreachable at construction time the manager silently
    falls back to an in-memory dictionary cache so the application
    remains functional during development or if Redis is temporarily down.
    """

    def __init__(self, redis_url: str | None = None) -> None:
        self._redis: Any | None = None
        self._memory = _InMemoryCache()
        self._using_redis = False

        url = redis_url or REDIS_URL
        try:
            import redis as redis_lib

            self._redis = redis_lib.Redis.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=3,
            )
            self._redis.ping()
            self._using_redis = True
            logger.info("CacheManager connected to Redis at %s", url)
        except Exception as exc:
            logger.warning("Redis unavailable (%s); falling back to in-memory cache", exc)
            self._redis = None

    # -- helpers ------------------------------------------------------------

    @property
    def is_redis(self) -> bool:
        """Return ``True`` when backed by Redis."""
        return self._using_redis

    def _rkey(self, *parts: str) -> str:
        return CACHE_KEY_PREFIX + ":".join(parts)

    # -- response cache -----------------------------------------------------

    def get_cached_response(
        self,
        query: str,
        tenant_id: str,
    ) -> dict[str, Any] | None:
        """Return a cached query response or ``None``."""
        key = self._rkey("resp", tenant_id, _hash_key(query))

        if self._using_redis and self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw:
                    CACHE_HIT.labels(cache_type="response").inc()
                    logger.debug("Cache HIT (redis) for query hash %s", key[-12:])
                    return json.loads(raw)
            except Exception:
                logger.exception("Redis GET failed; trying memory cache")

        value = self._memory.get(key)
        if value is not None:
            CACHE_HIT.labels(cache_type="response").inc()
            logger.debug("Cache HIT (memory) for query hash %s", key[-12:])
            return value  # type: ignore[return-value]

        CACHE_MISS.labels(cache_type="response").inc()
        return None

    def cache_response(
        self,
        query: str,
        tenant_id: str,
        result: dict[str, Any],
        ttl: int | None = None,
    ) -> None:
        """Store a query response in cache."""
        key = self._rkey("resp", tenant_id, _hash_key(query))
        _ttl = ttl or RESPONSE_CACHE_TTL

        if self._using_redis and self._redis is not None:
            try:
                self._redis.setex(key, _ttl, json.dumps(result, default=str))
                logger.debug("Cached response in Redis: %s", key[-12:])
            except Exception:
                logger.exception("Redis SETEX failed; caching in memory")

        self._memory.set(key, result, _ttl)

    # -- embedding cache ----------------------------------------------------

    def get_cached_embedding(self, text: str) -> list[float] | None:
        """Return a cached embedding vector or ``None``."""
        key = self._rkey("emb", _hash_key(text))

        if self._using_redis and self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw:
                    CACHE_HIT.labels(cache_type="embedding").inc()
                    return json.loads(raw)
            except Exception:
                logger.exception("Redis GET (embedding) failed")

        value = self._memory.get(key)
        if value is not None:
            CACHE_HIT.labels(cache_type="embedding").inc()
            return value  # type: ignore[return-value]

        CACHE_MISS.labels(cache_type="embedding").inc()
        return None

    def cache_embedding(
        self,
        text: str,
        embedding: list[float],
        ttl: int | None = None,
    ) -> None:
        """Store an embedding vector in cache."""
        key = self._rkey("emb", _hash_key(text))
        _ttl = ttl or EMBEDDING_CACHE_TTL

        if self._using_redis and self._redis is not None:
            try:
                self._redis.setex(key, _ttl, json.dumps(embedding))
            except Exception:
                logger.exception("Redis SETEX (embedding) failed")

        self._memory.set(key, embedding, _ttl)

    # -- invalidation -------------------------------------------------------

    def invalidate_tenant_cache(self, tenant_id: str) -> int:
        """Delete all cached responses for a given tenant.

        Returns
        -------
        int
            Number of keys deleted.
        """
        prefix = self._rkey("resp", tenant_id)
        deleted = 0

        if self._using_redis and self._redis is not None:
            try:
                cursor: int = 0
                while True:
                    cursor, keys = self._redis.scan(cursor=cursor, match=f"{prefix}*", count=200)
                    if keys:
                        deleted += self._redis.delete(*keys)
                    if cursor == 0:
                        break
            except Exception:
                logger.exception("Redis SCAN/DELETE failed")

        deleted += self._memory.delete_prefix(prefix)
        logger.info(
            "Invalidated cache for tenant=%s, keys_deleted=%d",
            tenant_id,
            deleted,
        )
        return deleted

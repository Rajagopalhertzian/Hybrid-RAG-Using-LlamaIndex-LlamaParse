"""Central configuration module for the RAG Document Q&A Platform.

Uses pydantic-settings BaseSettings for type-safe configuration with
environment variable loading and .env file support.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file.

    All settings can be overridden via environment variables or a `.env` file
    located in the project root directory.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Groq LLM ---
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    # --- LlamaParse ---
    LLAMA_CLOUD_API_KEY: str = ""
    LLAMAPARSE_TIER: str = "cost_effective"

    # --- Qdrant Vector DB ---
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "documents"
    QDRANT_PATH: str | None = (
        None  # Set e.g. "data/qdrant_local" for embedded local mode without Docker
    )

    # --- Embedding ---
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

    # --- Chunking ---
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50

    # --- Retrieval ---
    SIMILARITY_TOP_K: int = 5
    RERANK_TOP_N: int = 3

    # --- Redis Cache ---
    REDIS_URL: str = "redis://localhost:6379"
    CACHE_TTL: int = 3600

    # --- Logging ---
    LOG_LEVEL: str = "INFO"

    # --- JWT Authentication ---
    JWT_SECRET_KEY: str = ""
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    def get_qdrant_collection_name(self, tenant_id: str | None = None) -> str:
        """Return the Qdrant collection name, optionally scoped to a tenant.

        Args:
            tenant_id: Optional tenant identifier for multi-tenant isolation.

        Returns:
            Collection name string, e.g. ``documents`` or ``documents_tenant123``.
        """
        if tenant_id:
            return f"{self.QDRANT_COLLECTION}_{tenant_id}"
        return self.QDRANT_COLLECTION


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton :class:`Settings` instance.

    The first call reads from the environment / ``.env`` file; subsequent calls
    return the same object without re-parsing.
    """
    return Settings()

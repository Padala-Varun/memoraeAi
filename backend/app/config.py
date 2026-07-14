"""
Application configuration loaded from environment variables.
Uses pydantic-settings for validation and type safety.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for all services and database connections."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # --- Mistral AI ---
    MISTRAL_API_KEY: str

    # --- MongoDB ---
    MONGODB_URI: str
    MONGODB_DATABASE: str = "memorae_ai"

    # --- Neo4j ---
    NEO4J_URI: str
    NEO4J_USERNAME: str
    NEO4J_PASSWORD: str
    NEO4J_DATABASE: str

    # --- Qdrant ---
    QDRANT_URL: str
    QDRANT_API_KEY: str

    # --- App Settings ---
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    CORS_ORIGINS: str = "http://localhost:5173,https://memorae-ai.vercel.app"

    # --- Memory Tuning ---
    EMBEDDING_MODEL: str = "mistral-embed"
    REASONING_MODEL: str = "mistral-small-2506"
    EMBEDDING_DIMENSION: int = 1024
    QDRANT_COLLECTION_NAME: str = "episodic_memories"

    # --- Forgetting Parameters ---
    DECAY_LAMBDA: float = 0.05
    FORGETTING_THRESHOLD: float = 0.15
    HARD_FORGET_IMPORTANCE_THRESHOLD: int = 3
    HARD_FORGET_EPISODIC_DAYS: int = 30
    HARD_FORGET_SEMANTIC_DAYS: int = 60

    # --- Retrieval ---
    RETRIEVAL_TOP_K: int = 5
    DEDUP_SIMILARITY_THRESHOLD: float = 0.90
    CONFIDENCE_THRESHOLD: float = 0.6
    MIN_IMPORTANCE_SCORE: int = 3

    # --- Context Builder ---
    CONTEXT_TOKEN_BUDGET: int = 2000
    CONTEXT_CONVERSATION_TURNS: int = 6

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a list."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton settings instance."""
    return Settings()  # pyrefly: ignore

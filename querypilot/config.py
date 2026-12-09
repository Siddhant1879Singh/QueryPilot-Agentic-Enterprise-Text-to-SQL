"""Centralized configuration and environment variable management."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="QueryPilot")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # PostgreSQL
    database_url: str = Field(
        default="postgresql+psycopg://querypilot:querypilot@localhost:5432/querypilot_db"
    )
    database_readonly_url: str = Field(
        default=""
    )
    approved_schemas: str = Field(default="public")

    # Qdrant
    qdrant_url: str = Field(default="")
    qdrant_api_key: str = Field(default="")
    qdrant_path: str = Field(default=":memory:")
    qdrant_collection: str = Field(default="querypilot_schema")

    # Sentence Transformers
    embedding_model: str = Field(default="all-MiniLM-L6-v2")

    # LLM Provider
    llm_provider: Literal["openai", "anthropic", "google", "openai_compatible"] = Field(
        default="openai"
    )
    llm_model: str = Field(default="gpt-4o-mini")
    llm_api_key: str = Field(default="")
    llm_base_url: str = Field(default="")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)

    # Safety & Agent Bounds
    sql_max_rows: int = Field(default=100, ge=1, le=5000)
    sql_statement_timeout_ms: int = Field(default=5000, ge=500, le=60000)
    max_correction_attempts: int = Field(default=2, ge=0, le=5)
    retrieval_top_k: int = Field(default=8, ge=1, le=50)

    @property
    def effective_readonly_url(self) -> str:
        """Return read-only DB URL if configured, otherwise fall back to database_url."""
        return self.database_readonly_url.strip() or self.database_url

    @property
    def approved_schema_list(self) -> list[str]:
        """Return parsed list of approved database schemas."""
        return [s.strip() for s in self.approved_schemas.split(",") if s.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()

"""
Centralized pipeline configuration.

All tunable values (chunk size, model name, index type) live here instead
of being passed as scattered constructor defaults, so behaviour can be
changed in one place or overridden via PIPELINE_* environment variables.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the pipeline, sourced from env vars / .env."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="PIPELINE_", extra="ignore")

    # --- Embedding model ---
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # --- Chunking ---
    default_chunk_size_words: int = 20

    # --- Validation ---
    allowed_log_levels: frozenset[str] = frozenset({"INFO", "WARNING", "ERROR", "CRITICAL"})
    min_message_length: int = 5

    # --- Logging ---
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (avoids re-parsing env on every call)."""
    return Settings()

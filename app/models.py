"""Pydantic data contracts for raw ingestion and processed chunks."""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from app.core.config import get_settings


class RawLogRecord(BaseModel):
    """A single incoming log record, validated at the ingestion boundary."""

    record_id: str = Field(..., description="Unique record identifier")
    timestamp: datetime = Field(..., description="Event timestamp")
    server_id: str = Field(..., description="Target server ID")
    log_level: str = Field(..., description="Log severity (INFO, WARNING, ERROR, CRITICAL)")
    message: str = Field(..., min_length=5, description="Log payload message")
    cpu_utilization: Optional[float] = Field(None, ge=0.0, le=100.0)
    memory_utilization: Optional[float] = Field(None, ge=0.0, le=100.0)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        settings = get_settings()
        upper_v = v.upper()
        if upper_v not in settings.allowed_log_levels:
            raise ValueError(
                f"Invalid log_level: {v!r}. Must be one of {sorted(settings.allowed_log_levels)}"
            )
        return upper_v


class ProcessedDocumentChunk(BaseModel):
    """A chunk of a log record's text, ready for embedding and indexing."""

    chunk_id: str
    record_id: str
    server_id: str
    chunk_text: str
    token_estimate: int
    embedding: Optional[list[float]] = None


class QuarantinedRecord(BaseModel):
    """A raw record that failed validation, kept for inspection/reprocessing."""

    raw_payload: dict
    validation_errors: list[dict]


class SearchResult(BaseModel):
    """A single semantic search hit."""

    chunk_id: str
    record_id: str
    server_id: str
    chunk_text: str
    distance: float

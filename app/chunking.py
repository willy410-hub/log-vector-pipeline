"""Structured text chunking with metadata enrichment.

Also pure/dependency-free: turns validated log records into
ProcessedDocumentChunk objects with no embedding-model involvement,
so chunking logic can be tested in isolation.
"""
import uuid

from app.core.config import get_settings
from app.core.exceptions import EmptyBatchError
from app.core.logging import get_logger
from app.models import ProcessedDocumentChunk, RawLogRecord

logger = get_logger(__name__)


def transform_and_chunk(
    records: list[RawLogRecord],
    chunk_size_words: int | None = None,
) -> list[ProcessedDocumentChunk]:
    """
    Convert validated log records into batched text chunks.

    Raises EmptyBatchError if `records` is empty, since chunking nothing
    is almost always a caller bug (e.g. forgot to check quarantine output)
    rather than an intentional no-op.
    """
    if not records:
        raise EmptyBatchError("transform_and_chunk() received an empty records list.")

    settings = get_settings()
    size = chunk_size_words or settings.default_chunk_size_words

    chunks: list[ProcessedDocumentChunk] = []
    for record in records:
        structured_context = f"Server {record.server_id} reported {record.log_level}: {record.message}"
        words = structured_context.split()

        for i in range(0, len(words), size):
            chunk_slice = " ".join(words[i : i + size])
            chunks.append(
                ProcessedDocumentChunk(
                    chunk_id=str(uuid.uuid4()),
                    record_id=record.record_id,
                    server_id=record.server_id,
                    chunk_text=chunk_slice,
                    token_estimate=len(chunk_slice.split()),
                )
            )

    logger.info("Chunked %d records into %d chunks", len(records), len(chunks))
    return chunks

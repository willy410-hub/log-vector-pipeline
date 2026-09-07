"""Pipeline orchestrator: quarantine -> chunk -> embed & index -> search.

This class is a thin facade over the three independent modules
(quarantine, chunking, vector_index) for callers who want the original
all-in-one interface. Each stage can also be used standalone, which is
what the test suite does for the parts that don't need an embedding model.
"""
from typing import Any

from app.chunking import transform_and_chunk
from app.models import ProcessedDocumentChunk, QuarantinedRecord, RawLogRecord, SearchResult
from app.quarantine import extract_and_quarantine
from app.vector_index import VectorIndex


class LogVectorPipeline:
    """End-to-end ETL + vector ingestion pipeline for log records."""

    def __init__(self, embedding_model_name: str | None = None):
        self._vector_index = VectorIndex(embedding_model_name=embedding_model_name)

    def extract_and_quarantine(
        self, raw_records: list[dict[str, Any]]
    ) -> tuple[list[RawLogRecord], list[QuarantinedRecord]]:
        return extract_and_quarantine(raw_records)

    def transform_and_chunk(
        self, records: list[RawLogRecord], chunk_size_words: int | None = None
    ) -> list[ProcessedDocumentChunk]:
        return transform_and_chunk(records, chunk_size_words=chunk_size_words)

    def generate_embeddings_and_index(self, chunks: list[ProcessedDocumentChunk]) -> int:
        return self._vector_index.generate_embeddings_and_index(chunks)

    def vector_search(self, query: str, top_k: int = 2) -> list[SearchResult]:
        return self._vector_index.vector_search(query, top_k=top_k)

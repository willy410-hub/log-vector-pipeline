"""End-to-end integration test through the LogVectorPipeline facade."""
import pytest

from app.pipeline import LogVectorPipeline

pytestmark = pytest.mark.embedding


def test_full_pipeline_quarantine_chunk_index_search(valid_raw_record, invalid_raw_record):
    pipeline = LogVectorPipeline()

    valid, quarantine = pipeline.extract_and_quarantine([valid_raw_record, invalid_raw_record])
    assert len(valid) == 1
    assert len(quarantine) == 1

    chunks = pipeline.transform_and_chunk(valid, chunk_size_words=10)
    assert len(chunks) >= 1

    indexed_count = pipeline.generate_embeddings_and_index(chunks)
    assert indexed_count == len(chunks)

    results = pipeline.vector_search("database timeout", top_k=1)
    assert len(results) == 1
    assert results[0].record_id == "rec_001"

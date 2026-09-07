"""Tests for embedding generation, FAISS indexing, and semantic search.

Unlike test_quarantine.py and test_chunking.py, these tests DO load the
real SentenceTransformer model, so they need network access on first run
(to download the model) and are slower. Run them separately when offline:

    pytest tests/ --ignore=tests/test_vector_index.py
"""
import pytest

from app.chunking import transform_and_chunk
from app.core.exceptions import EmptyBatchError, IndexNotBuiltError
from app.quarantine import extract_and_quarantine
from app.vector_index import VectorIndex

pytestmark = pytest.mark.embedding


@pytest.fixture
def indexed_pipeline_data(valid_raw_record):
    raw_critical = {
        "record_id": "rec_101",
        "timestamp": valid_raw_record["timestamp"],
        "server_id": "srv-cluster-a",
        "log_level": "CRITICAL",
        "message": "Memory heap allocation exhausted in worker process causing crash",
        "cpu_utilization": 99.1,
        "memory_utilization": 99.8,
    }
    raw_info = {
        "record_id": "rec_102",
        "timestamp": valid_raw_record["timestamp"],
        "server_id": "srv-cluster-b",
        "log_level": "INFO",
        "message": "Routine health check passed successfully across all pods",
        "cpu_utilization": 12.0,
        "memory_utilization": 30.5,
    }
    records, _ = extract_and_quarantine([raw_critical, raw_info])
    chunks = transform_and_chunk(records, chunk_size_words=10)

    index = VectorIndex()
    index.generate_embeddings_and_index(chunks)
    return index


def test_generate_embeddings_and_index_returns_chunk_count(indexed_pipeline_data):
    # fixture already indexed; re-verify metadata is populated
    assert len(indexed_pipeline_data.chunk_metadata) >= 2


def test_generate_embeddings_raises_on_empty_chunks():
    index = VectorIndex()
    with pytest.raises(EmptyBatchError):
        index.generate_embeddings_and_index([])


def test_vector_search_finds_semantically_relevant_chunk(indexed_pipeline_data):
    results = indexed_pipeline_data.vector_search("out of memory heap crash", top_k=1)

    assert len(results) == 1
    assert results[0].record_id == "rec_101"


def test_vector_search_raises_before_index_is_built():
    index = VectorIndex()
    with pytest.raises(IndexNotBuiltError):
        index.vector_search("anything", top_k=1)


def test_search_result_includes_distance(indexed_pipeline_data):
    results = indexed_pipeline_data.vector_search("health check passed", top_k=1)

    assert results[0].distance >= 0.0

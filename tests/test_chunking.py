"""Tests for the chunking layer.

Also model-free — chunking is pure text manipulation over already-
validated RawLogRecord objects.
"""
import pytest

from app.chunking import transform_and_chunk
from app.core.exceptions import EmptyBatchError
from app.quarantine import extract_and_quarantine


def test_chunking_produces_at_least_one_chunk_per_record(valid_raw_record):
    records, _ = extract_and_quarantine([valid_raw_record])
    chunks = transform_and_chunk(records, chunk_size_words=10)

    assert len(chunks) >= 1
    assert all(c.record_id == "rec_001" for c in chunks)


def test_chunking_respects_chunk_size(valid_raw_record):
    valid_raw_record["message"] = "word " * 50  # force multiple chunks
    records, _ = extract_and_quarantine([valid_raw_record])
    chunks = transform_and_chunk(records, chunk_size_words=5)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_estimate <= 5


def test_chunking_uses_default_size_when_not_specified(valid_raw_record):
    records, _ = extract_and_quarantine([valid_raw_record])
    chunks = transform_and_chunk(records)  # no chunk_size_words passed

    assert len(chunks) >= 1


def test_chunking_raises_on_empty_records_list():
    with pytest.raises(EmptyBatchError):
        transform_and_chunk([])


def test_chunk_ids_are_unique(valid_raw_record):
    valid_raw_record["message"] = "word " * 50
    records, _ = extract_and_quarantine([valid_raw_record])
    chunks = transform_and_chunk(records, chunk_size_words=5)

    chunk_ids = {c.chunk_id for c in chunks}
    assert len(chunk_ids) == len(chunks)

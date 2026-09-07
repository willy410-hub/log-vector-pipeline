"""Tests for the quarantine/validation layer.

These tests never touch the embedding model — they run fast and need
no network access, since quarantine.py has no dependency on it.
"""
from app.quarantine import extract_and_quarantine


def test_valid_record_passes_quarantine(valid_raw_record):
    valid, quarantine = extract_and_quarantine([valid_raw_record])

    assert len(valid) == 1
    assert valid[0].record_id == "rec_001"
    assert len(quarantine) == 0


def test_invalid_record_is_quarantined(invalid_raw_record):
    valid, quarantine = extract_and_quarantine([invalid_raw_record])

    assert len(valid) == 0
    assert len(quarantine) == 1
    assert quarantine[0].raw_payload["record_id"] == "rec_002"


def test_mixed_batch_splits_correctly(valid_raw_record, invalid_raw_record):
    valid, quarantine = extract_and_quarantine([valid_raw_record, invalid_raw_record])

    assert len(valid) == 1
    assert len(quarantine) == 1


def test_log_level_is_normalized_to_uppercase(valid_raw_record):
    valid_raw_record["log_level"] = "error"
    valid, _ = extract_and_quarantine([valid_raw_record])

    assert valid[0].log_level == "ERROR"


def test_empty_batch_returns_empty_results():
    valid, quarantine = extract_and_quarantine([])

    assert valid == []
    assert quarantine == []


def test_quarantine_captures_validation_error_details(invalid_raw_record):
    _, quarantine = extract_and_quarantine([invalid_raw_record])

    error_fields = {err["loc"][0] for err in quarantine[0].validation_errors}
    assert "log_level" in error_fields
    assert "message" in error_fields
    assert "cpu_utilization" in error_fields

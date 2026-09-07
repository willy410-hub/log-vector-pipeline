"""Shared pytest fixtures."""
from datetime import datetime, timezone

import pytest


@pytest.fixture
def valid_raw_record() -> dict:
    return {
        "record_id": "rec_001",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "server_id": "srv-us-east-1",
        "log_level": "ERROR",
        "message": "Database connection timeout after 3 retries",
        "cpu_utilization": 88.5,
        "memory_utilization": 92.0,
    }


@pytest.fixture
def invalid_raw_record() -> dict:
    return {
        "record_id": "rec_002",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "server_id": "srv-eu-central-1",
        "log_level": "UNKNOWN_SEVERITY",
        "message": "err",  # too short
        "cpu_utilization": 150.0,  # out of bounds
    }

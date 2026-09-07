"""Data quality quarantine: validates raw records, isolating bad ones.

Kept separate from chunking/indexing so it can run (and be tested) with
zero dependency on the embedding model — validation is pure, fast, and
doesn't need a network connection.
"""
from typing import Any

from pydantic import ValidationError

from app.core.logging import get_logger
from app.models import QuarantinedRecord, RawLogRecord

logger = get_logger(__name__)


def extract_and_quarantine(
    raw_records: list[dict[str, Any]],
) -> tuple[list[RawLogRecord], list[QuarantinedRecord]]:
    """Validate raw records, separating valid ones from quarantined failures."""
    valid_records: list[RawLogRecord] = []
    quarantine_zone: list[QuarantinedRecord] = []

    for item in raw_records:
        try:
            valid_records.append(RawLogRecord(**item))
        except ValidationError as exc:
            quarantine_zone.append(
                QuarantinedRecord(raw_payload=item, validation_errors=exc.errors())
            )

    if quarantine_zone:
        logger.warning(
            "Quarantined %d/%d records due to validation failures",
            len(quarantine_zone),
            len(raw_records),
        )

    return valid_records, quarantine_zone

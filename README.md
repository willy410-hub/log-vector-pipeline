# Log Vector Pipeline

An ETL and vector-ingestion pipeline for log data: validates raw log
records, chunks them with metadata enrichment, generates dense embeddings,
and indexes them in FAISS for semantic search.

> **Note on scope:** this is a reference implementation of the ETL +
> vector-ingestion pattern (validation quarantine, chunking, embedding,
> indexing) rather than a deployed production service. Validation and
> chunking run entirely offline; embedding and search require downloading
> a small sentence-transformer model on first use.

---

## Key Features

- **Data quality quarantine** — strict Pydantic validation isolates
  malformed records (bad log levels, out-of-range metrics, short
  messages) instead of letting them corrupt downstream processing.
- **Structured chunking** — batched text chunking with token estimation
  and metadata tagging (`record_id`, `server_id`, `chunk_id`).
- **Vector indexing & semantic search** — dense embeddings via
  SentenceTransformers, indexed in FAISS (`IndexFlatL2`) for fast
  nearest-neighbor retrieval.
- **Lazy model loading** — the embedding model is only loaded the first
  time it's actually needed, not at import/construction time. Validation
  and chunking logic can be tested (and used) with zero network access.
- **Trimmed dependencies** — `requirements.txt` lists only the 5 packages
  the code actually imports, not a full `pip freeze` snapshot.

---

## What Changed From the Original Prototype

This is a rebuild of an earlier prototype. Two structural issues made the
original harder to test and maintain:

- **Eager model loading** — the original pipeline loaded the
  `SentenceTransformer` model inside `__init__`, so constructing the
  pipeline object at all required network access — even for tests that
  only exercised validation logic and never touched embeddings. Fixed by
  loading the encoder lazily, on first use.
- **Oversized `requirements.txt`** — the original file was a 57-package
  `pip freeze` dump, including packages never imported anywhere in the
  code (e.g. `SQLAlchemy`, `asyncpg`, `typer`, `pandas`). Trimmed to the
  5 packages actually used.

The single `ProductionAIDataPipeline` class has also been split into
three independent, single-responsibility modules (`quarantine.py`,
`chunking.py`, `vector_index.py`), with `pipeline.py` as a thin facade
that preserves the original one-class interface for callers who want it.

---

## Project Structure

```text
log-vector-pipeline/
├── app/
│   ├── models.py              # Pydantic contracts: RawLogRecord, ProcessedDocumentChunk, etc.
│   ├── quarantine.py           # Validation — no embedding-model dependency
│   ├── chunking.py             # Text chunking — no embedding-model dependency
│   ├── vector_index.py         # Embeddings + FAISS indexing (lazy-loaded model)
│   ├── pipeline.py             # Thin facade combining all three stages
│   └── core/
│       ├── config.py            # Centralized, env-driven settings
│       ├── logging.py           # Structured logging setup
│       └── exceptions.py        # Domain-specific exception types
├── tests/
│   ├── test_quarantine.py       # Fast, offline (6 tests)
│   ├── test_chunking.py         # Fast, offline (5 tests)
│   ├── test_vector_index.py     # Needs the embedding model (5 tests)
│   └── test_pipeline_integration.py  # End-to-end, needs the model (1 test)
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Use it

```python
from app.pipeline import LogVectorPipeline

pipeline = LogVectorPipeline()

raw_records = [
    {
        "record_id": "rec_001",
        "timestamp": "2026-08-28T10:00:00Z",
        "server_id": "srv-us-east-1",
        "log_level": "ERROR",
        "message": "Database connection timeout after 3 retries",
        "cpu_utilization": 88.5,
        "memory_utilization": 92.0,
    }
]

valid, quarantined = pipeline.extract_and_quarantine(raw_records)
chunks = pipeline.transform_and_chunk(valid)
pipeline.generate_embeddings_and_index(chunks)

results = pipeline.vector_search("database timeout", top_k=3)
```

---

## Running Tests

```bash
pip install -r requirements-dev.txt

# Fast tier: validation + chunking, no network needed
pytest -v -m "not embedding"

# Full suite, including embedding/FAISS tests (downloads the model on
# first run — needs network access)
pytest -v
```

---

## Extending

- **Change the embedding model:** set `PIPELINE_EMBEDDING_MODEL_NAME` in
  `.env` — no code changes needed.
- **Add a validation rule:** extend `RawLogRecord` in `app/models.py`.
- **Swap the vector store:** `vector_index.py` is the only module that
  imports `faiss` — replacing it with another vector DB only touches
  that one file, since `quarantine.py` and `chunking.py` have no
  dependency on it.

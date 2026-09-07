"""Vector embedding generation and FAISS indexing.

The embedding model is loaded lazily (on first use) rather than in
__init__. This matters because:
1. Constructing a VectorIndex for validation/chunking-only workflows
   (e.g. most unit tests) no longer requires downloading a model or
   having network access.
2. Import/startup time isn't paid unless embeddings are actually needed.
"""
from typing import Any

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import EmptyBatchError, IndexNotBuiltError
from app.core.logging import get_logger
from app.models import ProcessedDocumentChunk, SearchResult

logger = get_logger(__name__)


class VectorIndex:
    """Wraps a FAISS flat-L2 index plus its associated chunk metadata."""

    def __init__(self, embedding_model_name: str | None = None):
        settings = get_settings()
        self._model_name = embedding_model_name or settings.embedding_model_name
        self._encoder = None  # lazily initialized — see `encoder` property
        self._index = None  # lazily initialized once we know the embedding dim
        self.chunk_metadata: list[dict[str, Any]] = []

    @property
    def encoder(self):
        """Lazily construct and cache the SentenceTransformer encoder."""
        if self._encoder is None:
            # Imported here, not at module level, so importing this module
            # (and everything that depends on it) doesn't require torch /
            # sentence-transformers to even be installed unless embeddings
            # are actually used.
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model '%s'", self._model_name)
            self._encoder = SentenceTransformer(self._model_name)
        return self._encoder

    def _ensure_index(self):
        if self._index is None:
            import faiss

            embedding_dim = self.encoder.get_sentence_embedding_dimension()
            self._index = faiss.IndexFlatL2(embedding_dim)
        return self._index

    def generate_embeddings_and_index(self, chunks: list[ProcessedDocumentChunk]) -> int:
        """Embed each chunk's text and add it to the FAISS index."""
        if not chunks:
            raise EmptyBatchError("generate_embeddings_and_index() received an empty chunks list.")

        index = self._ensure_index()
        texts = [c.chunk_text for c in chunks]
        embeddings = self.encoder.encode(texts, convert_to_numpy=True, show_progress_bar=False)

        index.add(embeddings.astype(np.float32))

        for i, chunk in enumerate(chunks):
            chunk.embedding = embeddings[i].tolist()
            self.chunk_metadata.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "record_id": chunk.record_id,
                    "server_id": chunk.server_id,
                    "chunk_text": chunk.chunk_text,
                }
            )

        logger.info("Indexed %d chunks (index now has %d total)", len(chunks), index.ntotal)
        return len(chunks)

    def vector_search(self, query: str, top_k: int = 2) -> list[SearchResult]:
        """Run a semantic search against the index, returning the top-k matches."""
        if self._index is None or self._index.ntotal == 0:
            raise IndexNotBuiltError()

        query_vector = self.encoder.encode([query], convert_to_numpy=True)
        distances, indices = self._index.search(query_vector.astype(np.float32), top_k)

        results: list[SearchResult] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.chunk_metadata):
                meta = self.chunk_metadata[idx]
                results.append(SearchResult(**meta, distance=float(dist)))

        return results

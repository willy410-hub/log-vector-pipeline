"""Domain-specific exceptions for the pipeline."""


class PipelineError(Exception):
    """Base class for all pipeline-domain errors."""


class EmptyBatchError(PipelineError):
    """Raised when an operation is given an empty batch where records are required."""


class IndexNotBuiltError(PipelineError):
    """Raised when a search is attempted before any vectors have been indexed."""

    def __init__(self):
        super().__init__(
            "The vector index is empty. Call generate_embeddings_and_index() before searching."
        )

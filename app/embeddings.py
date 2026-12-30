"""Text embeddings behind a protocol, so tests and CI never call Voyage."""

import logging
import time
from typing import Literal, Protocol

import voyageai
import voyageai.error

logger = logging.getLogger("app.embeddings")

# Must match the vector(1024) column in db/schema.sql.
EMBEDDING_DIM = 1024
BATCH_SIZE = 128

InputType = Literal["document", "query"]


class EmbeddingsError(Exception):
    """Base class for every error the embeddings layer raises to the API layer."""


class EmbeddingsNotConfiguredError(EmbeddingsError):
    """No embeddings API key is configured."""


class EmbeddingsRequestError(EmbeddingsError):
    """The embeddings call failed or returned unusable output."""


class EmbeddingsClient(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class VoyageEmbeddingsClient:
    """Voyage embeddings. Documents and queries use different input_type values:
    Voyage prepends a different retrieval prompt to each, so mixing them up
    quietly lowers search quality."""

    def __init__(
        self,
        api_key: str,
        model: str,
        client: voyageai.Client | None = None,
    ) -> None:
        self._model = model
        # The SDK's own retries are enough here: one idempotent call per batch.
        self._client = client or voyageai.Client(api_key=api_key, max_retries=3, timeout=30)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._embed(texts[start : start + BATCH_SIZE], "document"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """Several queries in one request (at most BATCH_SIZE); used by the retrieval eval."""
        return self._embed(texts, "query")

    def _embed(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        if not texts:
            return []
        start = time.perf_counter()
        # Never log the texts or the key: counts, model and timing only.
        log_extra: dict[str, object] = {
            "model": self._model,
            "input_type": input_type,
            "count": len(texts),
        }
        try:
            result = self._client.embed(
                texts,
                model=self._model,
                input_type=input_type,
                output_dimension=EMBEDDING_DIM,
            )
        except voyageai.error.VoyageError as exc:
            log_extra["error_type"] = type(exc).__name__
            log_extra["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
            logger.warning("embeddings_call_failed", extra=log_extra)
            raise EmbeddingsRequestError("embeddings call failed") from None

        vectors = [[float(x) for x in vector] for vector in result.embeddings]
        if len(vectors) != len(texts) or any(len(v) != EMBEDDING_DIM for v in vectors):
            log_extra["error_type"] = "unexpected_shape"
            logger.warning("embeddings_call_failed", extra=log_extra)
            raise EmbeddingsRequestError("embeddings response has the wrong shape")

        log_extra["total_tokens"] = result.total_tokens
        log_extra["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        logger.info("embeddings_call", extra=log_extra)
        return vectors

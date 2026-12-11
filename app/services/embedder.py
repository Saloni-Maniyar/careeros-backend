"""Gemini embedding service with L2 normalisation."""

import math
from collections.abc import Sequence

from google import genai
from google.genai import types

from app.config import settings

_BATCH_SIZE = 100


class GeminiEmbeddingService:
    """Creates normalised embeddings through the Gemini API."""

    def __init__(
        self,
        client: genai.Client | None = None,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        """Create the service.

        Args:
            client: Optional pre-built client (useful for testing).
            model: Embedding model name; defaults to ``settings.embedding_model``.
            dimensions: Output dimensionality; defaults to ``settings.embedding_dim``.
        """
        self._client = client or genai.Client(api_key=settings.gemini_api_key)
        self._model = model or settings.embedding_model
        self._dimensions = dimensions or settings.embedding_dim

    @staticmethod
    def l2_normalize(vector: Sequence[float]) -> list[float]:
        """Scale ``vector`` to unit length (zero vectors are returned as-is)."""
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return list(vector)
        return [value / norm for value in vector]

    def _embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        """Embed ``texts`` in batches with the given Gemini ``task_type``."""
        config = types.EmbedContentConfig(
            task_type=task_type, output_dimensionality=self._dimensions
        )
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = list(texts[start : start + _BATCH_SIZE])
            response = self._client.models.embed_content(
                model=self._model, contents=batch, config=config
            )
            vectors.extend(
                self.l2_normalize(item.values) for item in response.embeddings
            )
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed resume chunks using ``RETRIEVAL_DOCUMENT``."""
        if not texts:
            return []
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a job description using ``RETRIEVAL_QUERY``."""
        return self._embed([text], "RETRIEVAL_QUERY")[0]

"""Generate embeddings via OpenAI text-embedding-3-small.

Embeddings always use OpenAI regardless of the LLM_PROVIDER setting,
because Anthropic does not offer an embedding API.
"""

from config import get_settings
from config.constants import EMBEDDING_BATCH_SIZE


class Embedder:
    """Embed text chunks using OpenAI's embedding API."""

    def __init__(self) -> None:
        from openai import OpenAI

        settings = get_settings()
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.embedding_model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns list of embedding vectors."""
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[i : i + EMBEDDING_BATCH_SIZE]
            response = self.client.embeddings.create(
                model=self.model, input=batch
            )
            all_embeddings.extend(
                [item.embedding for item in response.data]
            )
        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        response = self.client.embeddings.create(
            model=self.model, input=query
        )
        return response.data[0].embedding

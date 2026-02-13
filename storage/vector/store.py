"""Vector store operations: insert, query, delete using ChromaDB."""

from config.constants import COLLECTION_NAME, HNSW_SPACE
from storage.vector.config import get_chroma_client


class VectorStore:
    """Wrapper around ChromaDB collection for document chunk storage and retrieval."""

    def __init__(self) -> None:
        self.client = get_chroma_client()
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": HNSW_SPACE},
        )

    def add_chunks(
        self,
        chunk_ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict],
    ) -> None:
        """Insert or update chunks in the vector store."""
        self.collection.upsert(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def query(
        self, query_embedding: list[float], top_k: int = 5
    ) -> dict:
        """Retrieve top-k most similar chunks.

        Returns dict with keys: ids, documents, metadatas, distances.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return {
            "ids": results["ids"][0],
            "documents": results["documents"][0],
            "metadatas": results["metadatas"][0],
            "distances": results["distances"][0],
        }

    def delete_by_source(self, source_file: str) -> None:
        """Delete all chunks from a specific source file."""
        self.collection.delete(where={"source_file": source_file})

    def get_stats(self) -> dict:
        """Return collection stats."""
        return {
            "total_chunks": self.collection.count(),
            "collection_name": COLLECTION_NAME,
        }

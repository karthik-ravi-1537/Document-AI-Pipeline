"""Query result DTO returned by the RAG query engine."""

from dataclasses import dataclass


@dataclass
class QueryResult:
    """Result of a RAG query."""

    answer: str
    sources: list[dict]  # [{"source_file", "page_number", "snippet", "distance"}]
    model_used: str

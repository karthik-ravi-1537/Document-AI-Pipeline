"""RAG query engine: embed query -> retrieve chunks -> assemble context -> LLM answer."""

from config import get_settings
from config.constants import RAG_MAX_TOKENS, RAG_TEMPERATURE
from extraction.prompts import RAG_SYSTEM_PROMPT, RAG_USER_PROMPT
from ingestion.embedder import Embedder
from models.dto.query import QueryResult
from storage.vector.store import VectorStore


class QueryEngine:
    """Orchestrate the RAG pipeline: embed -> retrieve -> generate."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.embedder = Embedder()
        self.store = VectorStore()

    def query(self, question: str, top_k: int | None = None) -> QueryResult:
        """Execute a full RAG query."""
        top_k = top_k or self.settings.top_k

        # 1. Embed the query
        query_embedding = self.embedder.embed_query(question)

        # 2. Retrieve relevant chunks
        results = self.store.query(query_embedding, top_k=top_k)

        # 3. Assemble context with source labels
        context_parts: list[str] = []
        sources: list[dict] = []
        for doc, meta, dist in zip(
            results["documents"],
            results["metadatas"],
            results["distances"],
        ):
            label = (
                f"[Source: {meta.get('source_file', 'unknown')}, "
                f"Page {meta.get('page_number', '?')}]"
            )
            context_parts.append(f"{label}\n{doc}")
            sources.append(
                {
                    "source_file": meta.get("source_file"),
                    "page_number": meta.get("page_number"),
                    "snippet": doc[:200],
                    "distance": dist,
                }
            )

        context = "\n\n---\n\n".join(context_parts)

        # 4. Generate answer via LLM
        answer = self._generate(context, question)

        return QueryResult(
            answer=answer,
            sources=sources,
            model_used=self._model_name(),
        )

    def _generate(self, context: str, question: str) -> str:
        """Call the configured LLM to generate an answer."""
        user_message = RAG_USER_PROMPT.format(
            context=context, question=question
        )
        if self.settings.llm_provider == "anthropic":
            return self._generate_anthropic(user_message)
        return self._generate_openai(user_message)

    def _generate_openai(self, user_message: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key)
        response = client.chat.completions.create(
            model=self.settings.openai_model,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=RAG_TEMPERATURE,
        )
        return response.choices[0].message.content

    def _generate_anthropic(self, user_message: str) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key)
        response = client.messages.create(
            model=self.settings.anthropic_model,
            max_tokens=RAG_MAX_TOKENS,
            system=RAG_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
            temperature=RAG_TEMPERATURE,
        )
        return response.content[0].text

    def _model_name(self) -> str:
        if self.settings.llm_provider == "anthropic":
            return self.settings.anthropic_model
        return self.settings.openai_model

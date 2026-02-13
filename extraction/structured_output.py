"""LLM-based structured extraction with Pydantic validation and confidence scoring."""

import json

from config import get_settings
from config.constants import EXTRACTION_MAX_TOKENS, EXTRACTION_TEMPERATURE
from extraction.prompts import EXTRACTION_SYSTEM_PROMPT, EXTRACTION_USER_PROMPT
from ingestion.embedder import Embedder
from models.entities import SCHEMA_REGISTRY, BaseExtractionResult
from storage.vector.store import VectorStore


class StructuredExtractor:
    """Extract structured data from documents using LLM + Pydantic schemas."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.embedder = Embedder()
        self.store = VectorStore()

    def extract(
        self,
        question: str,
        schema_name: str,
        top_k: int | None = None,
    ) -> BaseExtractionResult:
        """Extract structured data matching the given schema.

        Args:
            question: What to extract, e.g. "Extract invoice details"
            schema_name: Key in SCHEMA_REGISTRY ("invoice", "insurance", "receipt")
            top_k: Number of chunks to retrieve for context

        Returns:
            Populated Pydantic model with confidence scores per field.
        """
        schema_cls = SCHEMA_REGISTRY.get(schema_name)
        if schema_cls is None:
            raise ValueError(
                f"Unknown schema: {schema_name}. "
                f"Available: {list(SCHEMA_REGISTRY.keys())}"
            )

        top_k = top_k or self.settings.top_k

        # 1. Retrieve relevant chunks
        query_embedding = self.embedder.embed_query(question)
        results = self.store.query(query_embedding, top_k=top_k)

        # 2. Assemble context
        context_parts: list[str] = []
        for doc, meta in zip(results["documents"], results["metadatas"]):
            label = (
                f"[Source: {meta.get('source_file', 'unknown')}, "
                f"Page {meta.get('page_number', '?')}]"
            )
            context_parts.append(f"{label}\n{doc}")
        context = "\n\n---\n\n".join(context_parts)

        # 3. Build schema description from Pydantic model
        schema_description = json.dumps(
            schema_cls.model_json_schema(), indent=2
        )

        # 4. Call LLM for extraction
        user_message = EXTRACTION_USER_PROMPT.format(
            context=context, schema_description=schema_description
        )
        raw_json = self._call_llm(user_message)

        # 5. Parse LLM output into Pydantic model
        cleaned = raw_json.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]

        data = json.loads(cleaned)

        # Inject metadata
        data["source_document"] = (
            results["metadatas"][0].get("source_file", "unknown")
            if results["metadatas"]
            else "unknown"
        )
        data["extraction_model"] = self._model_name()

        result = schema_cls.model_validate(data)
        if result.overall_confidence == 0.0:
            result.overall_confidence = result.compute_overall_confidence()

        return result

    def _call_llm(self, user_message: str) -> str:
        """Call LLM and return raw text response."""
        if self.settings.llm_provider == "anthropic":
            return self._call_anthropic(user_message)
        return self._call_openai(user_message)

    def _call_openai(self, user_message: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key)
        response = client.chat.completions.create(
            model=self.settings.openai_model,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=EXTRACTION_TEMPERATURE,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content

    def _call_anthropic(self, user_message: str) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key)
        response = client.messages.create(
            model=self.settings.anthropic_model,
            max_tokens=EXTRACTION_MAX_TOKENS,
            system=EXTRACTION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
            temperature=EXTRACTION_TEMPERATURE,
        )
        return response.content[0].text

    def _model_name(self) -> str:
        if self.settings.llm_provider == "anthropic":
            return self.settings.anthropic_model
        return self.settings.openai_model

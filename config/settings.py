"""Central configuration — loaded from .env, importable everywhere."""

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM provider
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    llm_provider: str = Field(default="openai")  # "openai" or "anthropic"
    openai_model: str = Field(default="gpt-4o")
    anthropic_model: str = Field(default="claude-sonnet-4-20250514")

    # Embeddings (always OpenAI — Anthropic has no embedding API)
    embedding_model: str = Field(default="text-embedding-3-small")

    # Vector store
    vector_store: str = Field(default="chroma")
    chroma_persist_dir: str = Field(default="./chroma_data")

    # Chunking
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)

    # RAG
    top_k: int = Field(default=5)

    # API
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


def get_settings() -> Settings:
    return Settings()

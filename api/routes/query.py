"""POST /query — RAG query endpoint."""

from fastapi import APIRouter

from extraction.query_engine import QueryEngine
from models.request.api import QueryRequest
from models.response.api import QueryResponse
from models.response.base import SourceInfo

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Ask a question against ingested documents."""
    engine = QueryEngine()
    result = engine.query(question=request.question, top_k=request.top_k)

    return QueryResponse(
        answer=result.answer,
        sources=[
            SourceInfo(
                source_file=s.get("source_file"),
                page_number=s.get("page_number"),
                snippet=s.get("snippet", ""),
                distance=s.get("distance", 0.0),
            )
            for s in result.sources
        ],
        model_used=result.model_used,
    )

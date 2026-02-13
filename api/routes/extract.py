"""POST /extract — structured extraction endpoint."""

from fastapi import APIRouter, HTTPException

from extraction.structured_output import StructuredExtractor
from models.entities import SCHEMA_REGISTRY
from models.request.api import ExtractRequest
from models.response.api import ExtractResponse

router = APIRouter()


@router.post("/extract", response_model=ExtractResponse)
async def extract_structured(request: ExtractRequest):
    """Extract structured data from ingested documents using a named schema."""
    if request.schema_name not in SCHEMA_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown schema: {request.schema_name}. "
                f"Available: {list(SCHEMA_REGISTRY.keys())}"
            ),
        )

    extractor = StructuredExtractor()
    try:
        result = extractor.extract(
            question=request.question,
            schema_name=request.schema_name,
            top_k=request.top_k,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Extraction failed: {e}"
        )

    return ExtractResponse(
        data=result.model_dump(),
        schema_name=request.schema_name,
        model_used=result.extraction_model,
        overall_confidence=result.overall_confidence,
    )

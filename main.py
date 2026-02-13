"""FastAPI application entry point."""

from fastapi import FastAPI

from api.routes import extract, ingest, query


app = FastAPI(
    title="Document AI Pipeline",
    description=(
        "RAG pipeline for document ingestion, querying, "
        "and structured extraction with confidence scoring"
    ),
    version="0.1.0",
)

app.include_router(ingest.router, tags=["Ingestion"])
app.include_router(query.router, tags=["Query"])
app.include_router(extract.router, tags=["Extraction"])

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/stats")
async def stats():
    from storage.vector.store import VectorStore

    store = VectorStore()
    return store.get_stats()

if __name__ == "__main__":
    import uvicorn

    from config import get_settings

    settings = get_settings()
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )

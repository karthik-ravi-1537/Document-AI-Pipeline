"""Project-wide constants — file types, LLM params, vector store config."""

# ---------------------------------------------------------------------------
# Supported document formats: extension -> internal file type
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".pptx": "pptx",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".tiff": "image",
    ".bmp": "image",
    ".txt": "txt",
    ".md": "txt",
    ".csv": "txt",
}

IMAGE_EXTENSIONS = tuple(
    ext for ext, ft in SUPPORTED_EXTENSIONS.items() if ft == "image"
)

# ---------------------------------------------------------------------------
# Image MIME types for vision API calls
# ---------------------------------------------------------------------------
MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tiff": "image/tiff",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}

# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
EMBEDDING_BATCH_SIZE = 100

# ---------------------------------------------------------------------------
# LLM parameters
# ---------------------------------------------------------------------------
RAG_TEMPERATURE = 0.1
EXTRACTION_TEMPERATURE = 0.0

CHART_MAX_TOKENS = 1000
RAG_MAX_TOKENS = 2000
EXTRACTION_MAX_TOKENS = 4000

# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------
COLLECTION_NAME = "documents"
HNSW_SPACE = "cosine"

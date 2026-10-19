from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

SLUG_PATTERN = r"^[a-z][a-z0-9_-]{1,39}$"


# ---------- search ----------

class SearchIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"query": "farm loan interest rate", "categories": ["banking"], "top_k": 5}]})

    query: str = Field(min_length=1, max_length=1000)
    categories: list[str] | None = Field(None, description="Limit to some of your categories; omit for all of them")
    top_k: int = Field(8, ge=1, le=50)
    alpha: float | None = Field(None, ge=0.0, le=1.0, description="1 = semantic only, 0 = keywords only; "
                                "default HYBRID_ALPHA (CV_ALPHA for resumes)")
    rerank: bool | None = Field(None, description="Re-rank with the cross-encoder; default RERANK_ENABLED")

    @field_validator("query")
    @classmethod
    def _strip(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query is empty")
        return value.strip()


class SearchResult(BaseModel):
    """A chunk. Document metadata (pages, slides, resume fields) is included when present."""
    model_config = ConfigDict(extra="allow")

    id: str
    score: float = Field(description="Rerank score when re-ranked, otherwise the hybrid score")
    retrieval_score: float | None = None
    text: str
    context: str
    category: str
    doc_title: str
    section: str
    source_path: str
    source_file: str


class SearchOut(BaseModel):
    query: str
    categories: list[str] | None = Field(description="The categories searched; null = every category")
    alpha: float
    reranked: bool
    candidates: int = Field(description="Hits fetched before re-ranking")
    results: list[SearchResult]


# ---------- categories ----------

class CategoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    slug: str
    description: str
    folders: list[str]
    loader: str | None
    chunk_size_tokens: int | None
    chunk_overlap_tokens: int | None
    created_at: datetime | None


class CategoryIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"slug": "mechanical", "description": "Machine manuals and maintenance procedures", "folders": ["Mechanical"]}]})

    slug: str = Field(pattern=SLUG_PATTERN, description="2-40 characters: lowercase letters, digits, '-', '_'")
    description: str = Field(default="", max_length=500, description="Shown to the chat router: say what is in it")
    folders: list[str] = Field(min_length=1, max_length=10, description="Folders under DATA_DIR holding its files")
    loader: str | None = Field(None, description="Force a loader (e.g. 'resume') instead of choosing by extension")
    chunk_size_tokens: int | None = Field(None, ge=100, le=4000)
    chunk_overlap_tokens: int | None = Field(None, ge=0, le=1000)


class CategoryPatch(BaseModel):
    description: str | None = Field(None, max_length=500)
    folders: list[str] | None = Field(None, min_length=1, max_length=10)
    loader: str | None = Field(None, description="'' clears it")
    chunk_size_tokens: int | None = Field(None, ge=0, le=4000, description="0 clears it")
    chunk_overlap_tokens: int | None = Field(None, ge=0, le=1000, description="0 keeps no overlap; omit to keep")


# ---------- index stats ----------

class CategoryStats(BaseModel):
    category: str
    files: int = Field(description="Files ingested successfully")
    failed_files: int
    chunks: int
    tokens: int
    last_ingested_at: datetime | None


class PineconeStats(BaseModel):
    index: str
    available: bool
    total_vectors: int | None = None
    dimension: int | None = None
    namespaces: dict[str, int] | None = None


class IndexStats(BaseModel):
    categories: list[CategoryStats]
    totals: CategoryStats
    bm25_fitted_at: datetime | None
    embedding_model: str
    embedding_dimensions: int
    pinecone: PineconeStats | None = Field(description="Index-wide numbers; only for users who see every category")

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

JobType = Literal["upload", "reingest", "run"]
JobStatus = Literal["queued", "running", "succeeded", "failed"]


class PreviewChunk(BaseModel):
    id: str
    token_count: int
    chunk_type: str | None
    context: str
    section: str
    text: str = Field(description="Up to 2,000 characters of the chunk")
    page_start: int | None = None
    page_end: int | None = None
    slide_start: int | None = None
    slide_end: int | None = None


class PreviewOut(BaseModel):
    filename: str
    category: str
    rel_path: str = Field(description="Where the file would be saved")
    chunk_count: int
    token_count: int
    est_cost_usd: float = Field(description="Embedding cost if ingested")
    warnings: list[str]
    error: str | None
    chunks: list[PreviewChunk]


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    type: str
    status: str
    stage: str
    done: int
    total: int
    params: dict
    report: dict | None = Field(description="The ingestion report once finished")
    error: str | None
    created_by: int | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class RunIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"categories": ["aviation"], "force": False, "prune": True, "refit_sparse": False, "dry_run": True}]})

    categories: list[str] | None = Field(None, description="Only these categories; omit for all")
    force: bool = Field(False, description="Re-embed files even if unchanged")
    prune: bool = Field(False, description="Remove vectors of files no longer on disk")
    refit_sparse: bool = Field(False, description="Refit BM25 on the whole corpus and re-ingest everything")
    dry_run: bool = Field(False, description="Load and chunk only; report counts and cost, write nothing")


class FileRef(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"rel_path": "ZX Bank/Loans.pdf"}]})

    rel_path: str = Field(min_length=1, max_length=1024, description="Path under DATA_DIR, e.g. 'ZX Bank/Loans.pdf'")


class FileOut(BaseModel):
    rel_path: str
    category: str
    status: str
    chunk_count: int
    token_count: int
    warnings: list[str]
    error: str | None
    updated_at: datetime | None


class DeletedOut(BaseModel):
    rel_path: str
    vectors_deleted: int
    removed_from_disk: bool

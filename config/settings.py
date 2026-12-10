from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys
    openai_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None

    # LangSmith
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "rag-ingestion"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # Database (PostgreSQL): users, categories, ingestion manifest, conversations, chat checkpoints
    database_url: SecretStr | None = None   # postgresql+psycopg://user:password@host:5432/dbname

    # Paths
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    categories_file: Path = Path("config/categories.yaml")
    prompts_dir: Path = Path("prompts")

    # Dense embeddings
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 768
    embedding_batch_size: int = Field(100, ge=1, le=2048)
    embedding_concurrency: int = Field(4, ge=1, le=16)
    embedding_price_per_million: float = 0.02  # USD, text-embedding-3-small

    # Sparse embeddings
    sparse_encoder: Literal["bm25"] = "bm25"

    # Pinecone
    pinecone_index_name: str = "multi-sector-rag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_namespace: str = "default"
    pinecone_metric: Literal["dotproduct"] = "dotproduct"  # required for hybrid sparse-dense records
    upsert_batch_size: int = Field(100, ge=1, le=1000)

    # Chunking (token counts use tokenizer_encoding)
    tokenizer_encoding: str = "cl100k_base"
    chunk_size_tokens: int = Field(500, ge=50)
    chunk_overlap_tokens: int = Field(60, ge=0)
    min_chunk_tokens: int = Field(50, ge=0)
    slide_merge_min_tokens: int = Field(80, ge=0)
    contextual_headers: bool = True

    # PDF parsing: PyMuPDF's layout model finds headings and tables far better than the
    # heuristic parser, at roughly 2 s per page. Set false for speed over structure.
    pdf_layout_model: bool = True

    # OCR
    ocr_enabled: bool = True
    tesseract_cmd: Path | None = None
    ocr_language: str = "eng"
    ocr_min_chars_per_page: int = 20

    # Runtime
    max_workers: int = Field(4, ge=1)
    log_level: str = "INFO"

    # Retrieval (Part 2)
    hybrid_alpha: float = Field(0.7, ge=0.0, le=1.0)
    cv_alpha: float = Field(0.5, ge=0.0, le=1.0)  # resumes lean more on exact skill keywords
    retrieval_top_k: int = Field(8, ge=1, le=50)       # passages handed to grading/answering
    max_query_rewrites: int = Field(2, ge=0, le=5)

    # Re-ranking: fetch rerank_candidates from Pinecone, re-order with a cross-encoder, keep retrieval_top_k
    rerank_enabled: bool = True
    rerank_model: str = "bge-reranker-v2-m3"            # 1024-token pairs; pinecone-rerank-v0 truncates at 512
    rerank_candidates: int = Field(30, ge=1, le=100)    # Pinecone's rerank batch limit is 100

    # Chat (Part 2)
    chat_model: str = "gpt-4.1-mini"        # writes the answers
    chat_fast_model: str = "gpt-4.1-mini"   # routing, grading, rewriting, titles, summaries
    chat_temperature: float | None = 0.2    # set empty for models that don't accept temperature
    history_max_tokens: int = Field(3000, ge=500)
    summarize_after_messages: int = Field(20, ge=4)
    keep_recent_messages: int = Field(6, ge=2)
    langsmith_chat_project: str = "rag-qa"

    # Files attached in chat: private to their conversation, kept in their own Pinecone namespace
    attachment_namespace: str = "attachments"
    attachment_max_mb: int = Field(10, ge=1, le=100)
    attachments_per_conversation: int = Field(5, ge=1, le=50)
    attachment_full_context_tokens: int = Field(3000, ge=0, le=20000)  # smaller files go to the answer whole
    attachment_top_k: int = Field(5, ge=1, le=20)                      # passages searched from larger files

    # API (FastAPI)
    environment: Literal["development", "production"] = "development"
    api_title: str = "CiteWise API"
    api_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    api_docs_enabled: bool = True                     # /docs and the OpenAPI schema
    cors_origins: str = "http://localhost:8501"       # comma-separated browser origins allowed to call the API
    api_base_url: str = "http://localhost:8010"       # where clients reach the API; run_api listens on its port

    # Authentication
    jwt_secret_key: SecretStr | None = None           # required for the API: at least 32 random bytes
    jwt_issuer: str = "rag-system"
    jwt_audience: str = "rag-system-api"
    jwt_access_minutes: int = Field(30, ge=1, le=1440)
    jwt_refresh_days: int = Field(7, ge=1, le=90)
    signup_enabled: bool = True
    signup_auto_approve: bool = False                 # demos only: grant the requested role without review
    password_min_length: int = Field(10, ge=8)
    login_max_failures: int = Field(5, ge=1)
    login_lockout_minutes: int = Field(15, ge=1)
    rate_limit_login: str = "5/minute"                # per client IP and per username
    rate_limit_signup: str = "3/hour"                 # per client IP
    rate_limit_refresh: str = "30/minute"             # per client IP
    rate_limit_chat: str = "30/minute"                # questions per user (each one costs OpenAI calls)
    rate_limit_search: str = "60/minute"              # searches per user (each one embeds the query)
    max_upload_mb: int = Field(25, ge=1, le=500)      # per file, for /ingest/preview and /ingest/upload
    max_upload_files: int = Field(20, ge=1, le=200)   # per /ingest/upload request
    max_request_mb: int = Field(100, ge=1, le=2000)   # whole request body for uploads; other requests: 1 MB
    trust_proxy_headers: bool = False                 # use X-Forwarded-For for the client IP (behind a proxy only)
    proxy_hops: int = Field(1, ge=1, le=5)            # proxies in front of the API (Cloud Run: 1; + a load balancer: 2)

    @property
    def jwt_secret(self) -> str:
        secret = self.jwt_secret_key.get_secret_value() if self.jwt_secret_key else ""
        if len(secret.encode()) < 32:
            raise RuntimeError("JWT_SECRET_KEY must be set to at least 32 random bytes, e.g. "
                               "python -c \"import secrets; print(secrets.token_urlsafe(64))\"")
        return secret

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    # Guardrails: only answer questions about the documents
    guardrails_enabled: bool = True
    max_question_chars: int = Field(2000, ge=100)

    # Web search fallback (Tavily)
    tavily_api_key: SecretStr | None = None
    web_search_enabled: bool = True
    tavily_max_results: int = Field(5, ge=1, le=20)
    tavily_search_depth: Literal["basic", "advanced"] = "basic"

    # Semantic answer cache (src/chat/cache.py): reuse an answer when a new question asks for exactly the
    # same information. Candidates come from embedding similarity; the fast model must confirm each one.
    answer_cache_enabled: bool = True
    answer_cache_similarity: float = Field(0.65, ge=0.5, le=1.0)   # candidates only; the model check decides
    answer_cache_max_verify: int = Field(2, ge=1, le=5)            # candidates checked by the model per question
    answer_cache_ttl_hours: int = Field(168, ge=1)

    # Answer-quality evaluation (PLAN_EVAL.md, config/eval.yaml): judges are tried in this order; free
    # ones first, the paid OpenAI key last and capped at eval_max_usd per run.
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    eval_judge_chain: str = "gemini,groq,openai"
    eval_max_usd: float = Field(1.0, ge=0)

    @field_validator("chat_temperature", mode="before")
    @classmethod
    def _empty_temperature_is_none(cls, value):
        return None if value in ("", None) else value

    @property
    def web_search_available(self) -> bool:
        return self.web_search_enabled and bool(self.tavily_api_key and self.tavily_api_key.get_secret_value())

    @field_validator("data_dir", "artifacts_dir", "categories_file", "prompts_dir", mode="after")
    @classmethod
    def _resolve_against_project_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("tesseract_cmd", mode="before")
    @classmethod
    def _empty_tesseract_is_none(cls, value):
        return None if value in ("", None) else value

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self):
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        return self

    @property
    def database_url_value(self) -> str:
        if not self.database_url or not self.database_url.get_secret_value():
            raise RuntimeError("DATABASE_URL is not set. Add it to .env, e.g. "
                               "DATABASE_URL=postgresql+psycopg://rag:<password>@localhost:5432/rag_system")
        return self.database_url.get_secret_value()

    @property
    def manifest_path(self) -> Path:
        """Legacy SQLite manifest; only read by scripts/migrate_to_postgres.py."""
        return self.artifacts_dir / "manifest.db"

    @property
    def chunk_cache_dir(self) -> Path:
        return self.artifacts_dir / "chunk_cache"

    @property
    def bm25_params_path(self) -> Path:
        return self.artifacts_dir / "bm25_params.json"

    @property
    def chat_db_path(self) -> Path:
        """Legacy SQLite chat store; only read by scripts/migrate_to_postgres.py."""
        return self.artifacts_dir / "chat.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()

# Operations

How to run, configure, maintain and deploy the system. For the first installation, start with [Getting started](getting-started.md).

**Contents:**
- [Command reference](#command-reference)
- [Configuration](#configuration-reference)
- [Ingestion](#ingestion-operations)
- [Database access](#database-access)
- [Docker](#running-in-docker)
- [Production](#production-checklist)
- [Monitoring](#monitoring)
- [Backups](#backups-and-recovery)
- [Troubleshooting](#troubleshooting)

---

## Command reference

Run from the project folder with the virtual environment active (`.\.venv\Scripts\Activate.ps1`), or replace `python` with `.\.venv\Scripts\python.exe`.

| Task | Command |
|---|---|
| Start / stop the database | `docker compose up -d db` / `docker compose stop db` |
| Run the API (reloads on code changes) | `python -m scripts.run_api` → http://localhost:8010/docs |
| Run the app | `streamlit run app/streamlit_app.py` → http://localhost:8501 |
| Run everything in Docker | `docker compose --profile app up -d --build` |
| Apply database migrations | `python -m alembic upgrade head` |
| Show the schema version | `python -m alembic current` |
| Seed categories / roles | `python -m scripts.seed_categories` / `python -m scripts.seed_roles` |
| Create an admin | `python -m scripts.create_admin --username admin --email you@example.com` |
| Make an existing user admin | `python -m scripts.create_admin --username alice --promote` |
| Reset a locked-out admin | `python -m scripts.create_admin --username admin --promote --reset-password` |
| Preview chunking (no API calls) | `python -m scripts.ingest --dry-run` |
| Inspect one file's chunks | `python -m scripts.inspect_chunks "data/ZX Bank/About ZX Bank Ltd.pdf"` |
| Ingest new or changed files | `python -m scripts.ingest --all` (or `--category cv`, `--path "data/ZX Bank"`) |
| Re-embed everything | `python -m scripts.ingest --all --force` |
| Remove vectors of deleted files | `python -m scripts.ingest --all --prune` |
| Refit BM25 and re-ingest | `python -m scripts.ingest --refit-sparse` |
| Search from the terminal | `python -m scripts.search "question" --category banking [--no-rerank]` |
| Chat from the terminal (server operator; no access limits) | `python -m scripts.chat` · `--list` · `--thread <id>` |
| Measure retrieval quality | `python -m scripts.eval_retrieval` |
| Check the whole setup | `python -m scripts.check_setup --online` |
| Run the tests | `pytest` (see [Development](development.md#tests)) |
| Browse the database in a browser | `docker compose up -d adminer` (see [Database access](#database-access)) |

## Configuration reference

All settings are read from `.env` (template: `.env.example`) and validated at startup by `config/settings.py`. The most important:

| Group | Setting | Default | Notes |
|---|---|---|---|
| Keys | `OPENAI_API_KEY`, `PINECONE_API_KEY` | — | Required |
| | `LANGSMITH_API_KEY`, `LANGSMITH_TRACING` | `true` | Tracing; turned off automatically without a key |
| | `TAVILY_API_KEY` | empty | Web-search fallback; empty disables it |
| Database | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `POSTGRES_PORT` | `rag`, —, `rag_system`, `5433` | Use a URL-safe password (letters, digits, `-`, `_`) |
| | `DATABASE_URL`, `TEST_DATABASE_URL` | — | `postgresql+psycopg://user:pass@localhost:5433/db` |
| Paths | `DATA_DIR`, `ARTIFACTS_DIR` | `data`, `artifacts` | Relative to the project folder |
| Embeddings | `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | `text-embedding-3-small`, `768` | Changing them needs a new index and re-ingestion |
| Pinecone | `PINECONE_INDEX_NAME`, `PINECONE_CLOUD`, `PINECONE_REGION`, `PINECONE_NAMESPACE` | `multi-sector-rag`, `aws`, `us-east-1`, `default` | |
| Chunking | `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS` | `500`, `60` | Per-category overrides in the category settings |
| Parsing | `PDF_LAYOUT_MODEL` | `true` | Better headings and tables, about 2 s per page; `false` is faster |
| | `OCR_ENABLED`, `TESSERACT_CMD`, `OCR_LANGUAGE` | `true`, —, `eng` | OCR for scanned pages |
| Chat | `CHAT_MODEL`, `CHAT_FAST_MODEL`, `CHAT_TEMPERATURE` | `gpt-4.1-mini` | The fast model routes, grades and summarises |
| Retrieval | `HYBRID_ALPHA`, `RETRIEVAL_TOP_K` | `0.7`, `8` | 1 = semantic only, 0 = keywords only; resumes use `CV_ALPHA` (0.5) |
| | `RERANK_ENABLED`, `RERANK_MODEL`, `RERANK_CANDIDATES` | `true`, `bge-reranker-v2-m3`, `30` | |
| Guardrails | `GUARDRAILS_ENABLED`, `MAX_QUESTION_CHARS` | `true`, `2000` | |
| Chat attachments | `ATTACHMENT_MAX_MB`, `ATTACHMENTS_PER_CONVERSATION` | `10`, `5` | Files attached in chat |
| | `ATTACHMENT_FULL_CONTEXT_TOKENS`, `ATTACHMENT_TOP_K` | `3000`, `5` | Smaller attachments go to the answer whole; larger ones return this many passages |
| | `ATTACHMENT_NAMESPACE` | `attachments` | Pinecone namespace; never searched by normal retrieval |
| Web search | `WEB_SEARCH_ENABLED`, `TAVILY_MAX_RESULTS`, `TAVILY_SEARCH_DEPTH` | `true`, `5`, `basic` | |
| API | `ENVIRONMENT` | `development` | `production` adds HSTS and stricter checks |
| | `API_BASE_URL`, `CORS_ORIGINS`, `API_DOCS_ENABLED` | `http://localhost:8010`, `http://localhost:8501`, `true` | |
| Auth | `JWT_SECRET_KEY` | — | Required; at least 32 random bytes |
| | `JWT_ACCESS_MINUTES`, `JWT_REFRESH_DAYS` | `30`, `7` | |
| | `SIGNUP_ENABLED`, `SIGNUP_AUTO_APPROVE` | `true`, `false` | Auto-approve is for demos only |
| Limits | `RATE_LIMIT_LOGIN`, `RATE_LIMIT_SIGNUP`, `RATE_LIMIT_CHAT`, `RATE_LIMIT_SEARCH` | `5/minute`, `3/hour`, `30/minute`, `60/minute` | Per user or IP |
| | `MAX_UPLOAD_MB`, `MAX_UPLOAD_FILES`, `MAX_REQUEST_MB` | `25`, `20`, `100` | |
| | `TRUST_PROXY_HEADERS` | `false` | `true` only behind a reverse proxy |
| Docker | `API_PORT`, `UI_PORT`, `ADMINER_PORT` | `8010`, `8501`, `5050` | Host ports for the containers |

## Ingestion operations

- **Unchanged files are skipped.** Each file's SHA-256 is recorded, so `--all` only processes new or changed files.
- **Changed files are replaced.** Old vectors are deleted after the new ones are uploaded.
- **Deleted files:** run with `--prune`, or delete them in the app (**Ingestion → Manage files**).
- **BM25** is fitted on the whole corpus the first time and saved to `artifacts/bm25_params.json`. After adding a lot of new material, run `--refit-sparse`, which re-ingests everything.
- **The chunk cache** in `artifacts/chunk_cache/` avoids re-parsing files; delete it to force re-parsing.
- **OCR:** install Tesseract and set `TESSERACT_CMD`. Without it, pages with no text layer are skipped and reported.
- **Run one ingestion at a time.** Don't run `scripts.ingest` while an API ingestion job is running; both write the same manifest and BM25 file.

## Database access

**Port 5433 is not a web page.** It's PostgreSQL's connection port. To look at the data:

- **In the browser (Adminer):** `docker compose up -d adminer`, then open http://localhost:5050/?pgsql=db&username=rag&db=rag_system and enter `POSTGRES_PASSWORD`.
  - On Adminer's plain login page, choose System **PostgreSQL**; the MySQL default gives "Connection refused".
  - The server is `db`, not `localhost`.
  - Adminer is reachable only from this computer.
- **SQL prompt:** `docker exec -it rag-system-db psql -U rag -d rag_system`, then `\dt` or `SELECT username, status FROM users;`.
- **pgAdmin, DBeaver or the VS Code extension:** host `localhost`, port **5433**, database `rag_system`, user `rag`.

### Using your own PostgreSQL server

Create a user and two databases (`rag_system`, and `rag_system_test` for the tests), point `DATABASE_URL` and `TEST_DATABASE_URL` at them, then run `python -m alembic upgrade head`.

### Schema changes

Edit `src/db/models.py`, then run `python -m alembic revision --autogenerate -m "describe the change"` and `python -m alembic upgrade head`. Review the generated file in `migrations/versions/` before applying it.

## Running in Docker

```powershell
docker compose --profile app up -d --build    # db → migrate (migrations + seeds) → api → ui
docker compose ps                             # api and ui become "healthy"
docker compose exec api python -m scripts.create_admin --username admin --email you@example.com
docker compose exec api python -m scripts.ingest --all
docker compose --profile app logs -f api
docker compose --profile app down             # stop; the database volume is kept
```

| Service | Role |
|---|---|
| `db` | PostgreSQL 18; data in the `pgdata` volume |
| `migrate` | One-off: `alembic upgrade head` plus the seeds, then exits |
| `api` | uvicorn with **one worker**; starts after `migrate` succeeds; health-checked |
| `ui` | Streamlit; starts when the API is healthy; gets only `API_BASE_URL`, no secrets |
| `adminer` | Optional database browser on `127.0.0.1:5050` |

- **Configuration** comes from `.env`. Compose points `DATABASE_URL` at the `db` service and the UI at `http://api:8010`.
- **Files:** `data/` and `artifacts/` are mounted, so documents, BM25 parameters and the chunk cache are shared with local runs.
- **Ports** are bound to `127.0.0.1`. Change them with `API_PORT` and `UI_PORT`, or stop the local `run_api` and `streamlit` first.
- **The image** is Python 3.12 slim with Tesseract, and runs as a non-root user. `.env`, `data/` and `artifacts/` are never copied into it.

## Production checklist

- **HTTPS:** put a reverse proxy (Caddy, nginx, Traefik) in front of the API and the UI. Set `API_BASE_URL=https://…` and `TRUST_PROXY_HEADERS=true`.
- **Settings:**
  - `ENVIRONMENT=production`: adds HSTS and refuses `CORS_ORIGINS=*`;
  - `API_DOCS_ENABLED=false`, unless the docs should be public;
  - `CORS_ORIGINS` set to your UI's origin only.
- **Secrets:** a long random `JWT_SECRET_KEY` and `POSTGRES_PASSWORD`. Never commit `.env` or share passwords in screenshots or chats.
- **Database:** don't publish PostgreSQL's port; remove `ports` from `db`, or bind it to `127.0.0.1`. Schedule backups (below).
- **One API process:** rate limits, chat turn slots and the job worker are in memory. To scale out, move them to Redis or PostgreSQL first.
- **Sign-up:** keep `SIGNUP_AUTO_APPROVE=false` and review requests in **Admin → Sign-up requests**. Set `SIGNUP_ENABLED=false` for invitation-only use, where admins create users.
- **First admin:** create it with `create_admin`, then manage everything else from the app.

## Monitoring

| What | Where |
|---|---|
| Liveness / readiness | `GET /api/v1/health`, `GET /api/v1/health/ready` (database and schema version, Pinecone, BM25, prompts, OpenAI key) |
| Request tracing | `X-Request-ID` on every response and log line; errors include it |
| LLM and retrieval traces | LangSmith projects `rag-qa` (chat, by `thread_id` and `user_id`) and `rag-ingestion` |
| Security events | **Admin → Audit log** (`audit_log` table) |
| Ingestion | **Ingestion → Jobs** (`jobs` table) |
| Retrieval quality | `python -m scripts.eval_retrieval` (hit@k, MRR) |

## Backups and recovery

| What | How |
|---|---|
| PostgreSQL | `docker compose exec db pg_dump -U rag rag_system > backup.sql`; restore with `psql` |
| Source documents | `data/`: back it up like any file share |
| Pinecone | Rebuildable from `data/` with `python -m scripts.ingest --all --force` (about $0.07 for the sample corpus). Chat attachments (`attachments` namespace) can't be rebuilt from `data/`; their texts are in the `chat_attachments` table, but users would need to re-attach the files. |
| BM25 parameters | `artifacts/bm25_params.json`: rebuildable with `--refit-sparse` |

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `alembic` / `streamlit` "is not recognized" | The virtual environment isn't active | `.\.venv\Scripts\Activate.ps1`, or `.\.venv\Scripts\python.exe -m alembic …` |
| `ModuleNotFoundError: psycopg` (or `fastapi`, …) | The global Python is running | Same as above |
| `No 'script_location' key` / `No module named 'scripts'` | Wrong folder | `cd` into the project folder first |
| `Activate.ps1 cannot be loaded` | PowerShell execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `connection refused` on port 5433 | Database not running | Start Docker Desktop, then `docker compose up -d db` |
| `JWT_SECRET_KEY must be set` / `DATABASE_URL is not set` | Missing in `.env` | Fill them in (see `.env.example`) |
| API: "address already in use" | Another program uses the port | `python -m scripts.run_api --port 8020`, and set `API_BASE_URL` to match |
| App: "Can't reach the API" | The API isn't running, or `API_BASE_URL` is wrong | Start `python -m scripts.run_api` |
| `/health/ready` reports `schema` not ok | Migrations not applied | `python -m alembic upgrade head` |
| Adminer: "Connection refused" | System set to MySQL | Choose **PostgreSQL**, server `db` |
| A user's new role doesn't show | The page was loaded before the change | Reload the page |
| Chat says "no access" unexpectedly | The user's roles don't cover that category | Check **Admin → Users → effective categories** |
| Uploaded file not found by chat | The job failed, or the PDF is a scan | Check **Ingestion → Jobs**; install Tesseract for scans |
| `alembic upgrade head` prints red `INFO` lines | Normal log output in some terminals | Nothing to fix unless it ends in an error |
| VS Code says packages are "not installed" | VS Code uses another interpreter | **Python: Select Interpreter** → `.venv\Scripts\python.exe` |

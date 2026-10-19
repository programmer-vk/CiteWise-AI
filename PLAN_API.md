# Plan: FastAPI layer, Authentication and PostgreSQL

Goal: expose the RAG system (chat, search, ingestion, administration) as a secured REST API,
with self-service sign-up, role-based and category-based access, and PostgreSQL as the single
database for the whole project. The Streamlit app becomes a client of this API.

Retrieval and ingestion logic don't change. The API wraps the existing services
(`ChatService`, `run_ingestion`, `HybridSearcher`, `admin.py`). Conventions follow
`fastapi_blog`:
- async SQLAlchemy 2.0 sessions;
- one `APIRouter` per resource;
- `Annotated[..., Depends(...)]` dependencies;
- Pydantic schemas.

## Decisions (confirmed)

1. **Sign-up.** Anyone can sign up through a form and sign in. Access is granted by role. For now the roles are **Admin** and **category specialists**, such as an HR specialist (`cv`), a Technical specialist (`technical`) or a Mechanical specialist (a future category). A new account requests a role and gets no document access until an admin approves it (section 2).
2. **Streamlit** goes through the API for everything.
3. **Access is restricted by role.** Each role grants a set of **categories** and a set of **permissions**. The server enforces both on every request, including the Pinecone search filter.
4. **PostgreSQL holds everything:**
   - users, roles, tokens, API keys;
   - jobs and the audit log;
   - categories (moved out of the YAML);
   - the ingestion manifest;
   - the conversation list;
   - LangGraph chat checkpoints.

   Only large files stay on disk: source documents, BM25 parameters and the chunk cache. Development uses the local **PostgreSQL 18** service already running on port 5432. A `docker-compose.yml` is provided for other machines.

---

## 1. Architecture

```
 Streamlit (login, sign-up, chat, ingestion, admin) ─┐
 scripts / CLI (API keys) ───────────────────────────┼─► FastAPI /api/v1 ─► auth: JWT / API key
 other clients ──────────────────────────────────────┘        │            ─► permissions + categories
                                                               ▼
        ChatService (LangGraph) · HybridSearcher + reranker · run_ingestion · admin
                    │                                   │
             PostgreSQL (one database)            Pinecone · OpenAI · LangSmith · Tavily
             users, roles, categories, manifest,
             conversations, checkpoints, jobs, audit
```

- **Sync services in a thread pool.** The services are synchronous (LangGraph, Pinecone, OpenAI). Endpoints run them in FastAPI's thread pool, and streaming uses `iterate_in_threadpool`, so the event loop never blocks.
- **Long work as jobs.** Ingestion runs as a background **job**: the endpoint returns a `job_id` and the client polls for progress.
- **One database driver: psycopg 3.**
  - The API uses SQLAlchemy async (`postgresql+psycopg://`).
  - Scripts and the ingestion pipeline use SQLAlchemy sync over the same driver.
  - LangGraph's `PostgresSaver` uses a psycopg connection pool.

---

## 2. Sign-up, roles and access

### Sign-up flow

```
Sign-up form ──► account created (status: pending, no roles) ──► user can sign in
   username, email, password,         │                          sees "access request pending"
   full name, requested role,         ▼                          (no chat, no documents)
   reason (optional)             admin reviews request
                                      ├─ approve (requested role or another) ──► status active, role assigned
                                      └─ reject (with note) ─────────────────► status rejected
```

- **Requestable roles:** the sign-up form offers only roles marked `requestable`, i.e. the specialist roles. Admin can never be requested.
- **Bootstrap:** the first admin is created with `python -m scripts.create_admin`.
- **Settings:** `SIGNUP_ENABLED=true` and `SIGNUP_AUTO_APPROVE=false`. Auto-approve grants the requested role immediately; it's meant for demos.
- **Later:** email verification and approval notifications (needs SMTP), and a CAPTCHA on the sign-up form. Sign-up is rate-limited from day one.

### Roles are data, not code

Admins create and edit roles through the API, so adding "Mechanical specialist" later needs no code change. A user can hold several roles. Their **effective access** is the union of all their roles.

| Role (seeded) | Categories | Permissions |
|---|---|---|
| `admin` | all (including future ones) | all |
| `hr_specialist` | `cv` | chat, search, ingest, manage_files |
| `technical_specialist` | `technical` | chat, search, ingest, manage_files |
| `banking_specialist` | `banking` | chat, search, ingest, manage_files |
| `aviation_specialist` | `aviation` | chat, search, ingest, manage_files |
| `automotive_specialist` | `automotive` | chat, search, ingest, manage_files |
| `education_specialist` | `education` | chat, search, ingest, manage_files |
| `mechanical_specialist` | (a `mechanical` category, created when its documents arrive) | chat, search, ingest, manage_files |

**Permissions:**

| Permission | Allows |
|---|---|
| `chat`, `search` | Ask questions and search, only within the role's categories |
| `ingest`, `manage_files` | Upload, preview, ingest, re-ingest and delete files, only in the role's categories |
| `manage_categories` | Create and edit categories |
| `manage_users`, `manage_roles` | Approve sign-ups, assign roles, deactivate users; create and edit roles |
| `run_reindex` | Full re-index, BM25 refit, prune |
| `view_audit` | Read the audit log |

The seeded specialist permissions are defaults; an admin can remove `ingest` from a role, for example.

### Where access is enforced (server-side, every request)

| Area | Rule |
|---|---|
| Chat retrieval | The Pinecone filter is always `category $in <effective categories>`. The router's pick is intersected with them. If the user asks about a category they can't access, they get a fixed reply from `prompts/guardrails/refuse_no_access.yaml`, e.g. "You don't have access to resume documents". |
| Users with no categories (pending) | Chat answers "your access request is pending". Nothing is searched. |
| Search API | The same category filter. |
| Ingestion | Upload, preview and ingest only into the user's categories. The file list shows only their categories. |
| Conversations | Owner-only, so user A can't read B's chat by guessing its id (an "IDOR" bug). |
| Web search (Tavily) | Unchanged rules, and still never used for `cv`. |
| Streamlit | Tabs are shown or hidden by permission. This is convenience only: the API enforces everything regardless of what the UI shows. |

If a user's roles change, their past conversations stay visible to them, but new answers follow their current access.

### Credentials

| Mechanism | For | Details |
|---|---|---|
| Password login | People | `POST /auth/token` (OAuth2 password form; the Swagger "Authorize" button works). Argon2 hashing via `pwdlib`. Minimum 10 characters, and the password must not contain the username or email. |
| JWT access token | Every request | HS256, 30 minutes. Claims: `sub`, `exp`, `iat`, `iss`, `aud`, `jti`. Roles are **not** trusted from the token: they're loaded from the DB, so an approval or revocation takes effect immediately. |
| Refresh token | Staying signed in | Random value, stored hashed, 7 days. A new one is issued on every refresh. If an old one is reused, its whole token family is revoked, because that suggests theft. Logout revokes it. |
| API keys | Scripts and integrations | `rag_<prefix>_<secret>`. Only a hash is stored, and the key is shown once. Header `X-API-Key`. A key has the owner's access or a narrower subset. |
| Brute-force protection | Login and sign-up | Rate limits per IP and per username. An account is locked for 15 minutes after 5 failed logins. |

### Dependencies (in `src/api/deps.py`)

```python
CurrentUser  = Annotated[User, Depends(get_current_user)]            # JWT or API key -> 401
ActiveUser   = Annotated[User, Depends(get_active_user)]             # 403 if pending / rejected / inactive
Access       = Annotated[AccessContext, Depends(get_access)]         # effective categories + permissions
def require(permission: str) -> Depends                              # 403 without the permission
def require_category(slug: str, access: AccessContext) -> None       # 403 outside the user's categories
DB           = Annotated[AsyncSession, Depends(get_db)]
Chat         = Annotated[ChatService, Depends(get_chat_service)]
```

---

## 3. API endpoints (`/api/v1`)

**Auth**

| Method | Path | Access | Purpose |
|---|---|---|---|
| POST | `/auth/signup` | public | Sign-up form (username, email, password, full name, requested role, reason) |
| GET | `/auth/signup/roles` | public | Requestable roles, for the form's dropdown |
| POST | `/auth/token` | public | Log in; returns access + refresh tokens |
| POST | `/auth/refresh` | refresh token | Rotate tokens |
| POST | `/auth/logout` | user | Revoke the refresh token |
| GET | `/auth/me` | user | Profile, status, roles, effective categories and permissions |
| POST | `/auth/change-password` | user | Change own password |

**Administration**

| Method | Path | Permission | Purpose |
|---|---|---|---|
| GET | `/admin/signup-requests` | manage_users | Pending requests |
| POST | `/admin/signup-requests/{user_id}/approve` | manage_users | Approve with the requested role or others |
| POST | `/admin/signup-requests/{user_id}/reject` | manage_users | Reject, with a note |
| GET / POST | `/admin/users` | manage_users | List / create users |
| GET / PATCH | `/admin/users/{id}` | manage_users | View / change roles, status, deactivate |
| GET / POST | `/admin/roles` | manage_roles | List / create roles (categories + permissions + requestable) |
| PATCH / DELETE | `/admin/roles/{id}` | manage_roles | Edit / delete a role (not system roles) |
| GET | `/admin/audit` | view_audit | Audit log (filter by user, action, date) |

**API keys**

| Method | Path | Access | Purpose |
|---|---|---|---|
| GET / POST | `/me/api-keys` | active user | List / create own keys |
| DELETE | `/me/api-keys/{id}` | active user | Revoke a key |

**Chat**

| Method | Path | Access | Purpose |
|---|---|---|---|
| GET / POST | `/chat/conversations` | active user / chat | List own / create |
| GET / PATCH / DELETE | `/chat/conversations/{id}` | owner | Messages + sources / rename / delete |
| POST | `/chat/conversations/{id}/messages` | owner + chat | Ask; returns a JSON answer + sources |
| POST | `/chat/conversations/{id}/messages/stream` | owner + chat | Ask; Server-Sent Events (`status`, `token`, `done`, `error`) |

**Search and catalogue**

| Method | Path | Access | Purpose |
|---|---|---|---|
| POST | `/search` | search | Hybrid search + rerank within the user's categories |
| GET | `/categories` | active user | Categories the user can access |
| POST / PATCH | `/categories` / `/categories/{slug}` | manage_categories | Create / edit (description, folder, loader, chunk overrides) |
| GET | `/index/stats` | active user | Counts for the user's categories (all of them for an admin) |

**Ingestion**

| Method | Path | Access | Purpose |
|---|---|---|---|
| POST | `/ingest/preview` | ingest + category | Multipart file; returns chunks, nothing saved |
| POST | `/ingest/upload` | ingest + category | Files + category; saved to `DATA_DIR` and ingested as a job, returns `job_id` |
| POST | `/ingest/run` | run_reindex | Job: all / category / force / prune / refit BM25 |
| GET | `/ingest/jobs`, `/ingest/jobs/{id}` | creator or admin | Status, stage, progress, report |
| GET | `/ingest/files` | manage_files | Manifest rows in the user's categories (filter, paginate) |
| POST | `/ingest/files/reingest` | manage_files + category | Re-ingest one file as a job |
| DELETE | `/ingest/files` | manage_files + category | Remove a file from the index (optionally from disk) |

**System**

| Method | Path | Access | Purpose |
|---|---|---|---|
| GET | `/health` | public | Liveness |
| GET | `/health/ready` | public | PostgreSQL, Pinecone and BM25 file reachable |

- `rel_path` always travels in the body or query, never as a path segment. It is resolved and checked to be inside `DATA_DIR` and inside the user's category folders.
- All errors share one shape: `{"error": {"code", "message", "request_id"}}`. Stack traces are never returned.

---

## 4. PostgreSQL data model

One database, `rag_system`. Schema changes are managed with **Alembic**; LangGraph creates and owns its own checkpoint tables.

| Table | Columns |
|---|---|
| `users` | id, username (unique), email (unique, case-insensitive), full_name, password_hash, status (`pending` / `active` / `rejected` / `disabled`), failed_logins, locked_until, created_at, last_login_at |
| `signup_requests` | id, user_id, requested_role_id, reason, status, reviewed_by, reviewed_at, review_note |
| `roles` | id, name (unique), description, is_system, requestable, all_categories (bool, admin only) |
| `role_categories` | role_id, category_slug |
| `role_permissions` | role_id, permission |
| `user_roles` | user_id, role_id, granted_by, granted_at |
| `refresh_tokens` | id, user_id, token_hash, family_id, expires_at, revoked_at, created_at, user_agent, ip |
| `api_keys` | id, user_id, name, prefix, key_hash, categories (subset, JSON), expires_at, last_used_at, revoked_at |
| `categories` | slug (PK), description, folders (array), loader, chunk_size_tokens, chunk_overlap_tokens, created_by, created_at |
| `ingested_files` | rel_path (PK), category, file_hash, status, chunk_count, token_count, chunk_ids (text[]), warnings (JSON), error, updated_at, ingested_by |
| `conversations` | thread_id (PK), user_id, title, created_at, updated_at, message_count |
| `jobs` | id, type, params (JSON), status, stage, done, total, report (JSON), error, created_by, created_at, started_at, finished_at |
| `audit_log` | id, user_id, action, target, details (JSON), ip, created_at |
| LangGraph checkpoints | Created by `PostgresSaver.setup()` |

`ingested_files` replaces `manifest.db`. `categories` replaces `categories.yaml`; the YAML becomes the seed and export format.

### Moving the existing SQLite data (one-time script: `scripts/migrate_to_postgres.py`)

| Source | Target | Notes |
|---|---|---|
| `artifacts/manifest.db` | `ingested_files` | **Required.** Keeps all 2,720 file records and their chunk ids, so nothing is re-embedded and Pinecone stays in sync. |
| `config/categories.yaml` | `categories` + seeded roles | The seven roles above are seeded from it. |
| `artifacts/chat.db` (conversations + checkpoints) | `conversations` + LangGraph checkpoints | Best effort: each thread's final state (messages, sources, summary) is written into `PostgresSaver` and assigned to the first admin. These are test chats, so dropping them is also fine; your choice when we run it. |

The SQLite files are kept as a backup until the migration is verified, by comparing counts with Pinecone.

---

## 5. Changes to existing code

| File | Change |
|---|---|
| `config/settings.py` | `DATABASE_URL`, JWT, CORS, sign-up, upload and rate-limit settings |
| `config/categories.py` | `get_categories()` reads the `categories` table (sync). `add_category` writes to it. YAML is kept for seeding and export. |
| `src/ingestion/manifest.py` | Same interface, backed by the `ingested_files` table (SQLAlchemy sync) |
| `src/chat/memory/checkpointer.py` | `PostgresSaver` with a psycopg `ConnectionPool` instead of `SqliteSaver` |
| `src/chat/memory/conversations.py` | Postgres-backed, with `user_id` and owner-filtered queries |
| `src/chat/service.py` | `ask` / `history` / ... take an `AccessContext` (user id, categories). `user_id` added to LangSmith metadata. |
| `src/chat/state.py`, `nodes.py` | `allowed_categories` in the state. `analyze` intersects with it; `retrieve` always filters by it; a new `refuse_no_access` path is added. |
| `prompts/guardrails/` | New `refuse_no_access.yaml` and `refuse_pending.yaml` |
| `app/` | All calls go through `app/api_client.py`. New pages: login, sign-up, pending status, admin (requests, users, roles, audit). Tabs depend on permissions. |
| `scripts/*` | Ingestion scripts keep working directly against the DB. `create_admin`, `seed_roles` and `migrate_to_postgres` are new. |

**Settings:**
- **Database:** `DATABASE_URL=postgresql+psycopg://rag:<password>@localhost:5432/rag_system`
- **Tokens:** `JWT_SECRET_KEY` (required, ≥ 32 bytes), `JWT_ACCESS_MINUTES=30`, `JWT_REFRESH_DAYS=7`
- **Sign-up:** `SIGNUP_ENABLED=true`, `SIGNUP_AUTO_APPROVE=false`
- **Limits:** `CORS_ORIGINS=http://localhost:8501`, `MAX_UPLOAD_MB=25`, `RATE_LIMIT_LOGIN=5/minute`, `RATE_LIMIT_SIGNUP=3/hour`, `RATE_LIMIT_CHAT=30/minute`
- **Streamlit:** `API_BASE_URL=http://localhost:8000`

**New dependencies:**
- **Database:** `psycopg[binary,pool]`, `sqlalchemy[asyncio]`, `alembic`, `langgraph-checkpoint-postgres`
- **API:** `fastapi[standard]`, `pyjwt`, `pwdlib[argon2]`, `email-validator`, `slowapi`
- **Streamlit client and tests:** `httpx`

---

## 6. Folder structure (new parts)

```
rag-system/
├── src/db/                     # shared by API, pipeline and scripts
│   ├── engine.py               # sync + async engines/sessions from DATABASE_URL
│   └── models.py               # all SQLAlchemy models (users, roles, categories, files, conversations, jobs, audit)
├── src/api/
│   ├── main.py                 # app factory: routers, CORS, middleware, exception handlers, lifespan
│   ├── security.py             # Argon2, JWT, refresh rotation, API keys
│   ├── access.py               # AccessContext: effective categories/permissions from roles
│   ├── deps.py                 # get_db, get_current_user, get_active_user, get_access, require(...)
│   ├── errors.py               # error schema, handlers, request-id middleware
│   ├── schemas/                # auth, users, roles, chat, search, ingest, categories, common
│   ├── routers/                # auth, admin, me, chat, search, categories, ingest, index, health
│   └── services/               # jobs.py (worker + store), audit.py, signup.py
├── migrations/                 # Alembic (env.py uses src/db/models.py)
├── scripts/create_admin.py, seed_roles.py, migrate_to_postgres.py
├── app/api_client.py           # httpx client: login/refresh, SSE chat, uploads, admin calls
├── app/views/login.py, signup.py, pending.py, admin.py
├── docker-compose.yml          # optional: postgres + api + streamlit for other machines
└── tests/api/                  # auth, signup/approval, permissions, categories, chat, ingest, jobs
```

**Run:**

```powershell
alembic upgrade head
python -m scripts.seed_roles
python -m scripts.create_admin
fastapi dev src/api/main.py                 # API on :8000, docs at /docs
streamlit run app/streamlit_app.py          # UI on :8501, talks to the API
```

**One-time PostgreSQL setup** on your local server, using pgAdmin or `"C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres`:

```sql
CREATE USER rag WITH PASSWORD '<strong password>';
CREATE DATABASE rag_system OWNER rag;
CREATE DATABASE rag_system_test OWNER rag;   -- used by the test suite
```

---

## 7. Background jobs

- **Version 1:** a `jobs` table plus one in-process worker thread. Ingestion runs one job at a time, which avoids manifest and BM25 races. `run_ingestion(..., progress=...)` writes the stage and counts to the job row.
- **On startup:** jobs left `running` by a crash are marked `failed` and can be re-run.
- **Later, for several API instances:** a Redis-based queue (ARQ, RQ or Celery) with the same endpoints. PostgreSQL's `SELECT ... FOR UPDATE SKIP LOCKED` can also serve as the queue without adding Redis.

---

## 8. Security checklist

- [x] The app refuses to start without a strong `JWT_SECRET_KEY`. All secrets come only from `.env`.
- [x] Passwords are Argon2-hashed. Refresh tokens and API keys are stored hashed, and a key is shown once.
- [x] Roles and status are loaded from the DB on every request; tokens are never trusted for them.
- [x] Pending, rejected and disabled accounts can sign in only to see their status: no chat, search or ingestion.
- [x] Category access is enforced in the Pinecone filter, uploads, file listings and file operations.
- [x] Every conversation, job and API-key endpoint checks ownership (no IDOR).
- [x] Sign-up: rate-limited, admin can't be requested, generic errors (no "user exists" leaks on login), email format validated.
- [x] Uploads: extension allow-list, size limit, `safe_filename`, file type checked by its first bytes rather than its name, saved only in the category's folder.
- [x] `rel_path` is resolved and checked to be inside `DATA_DIR` and the user's category folders.
- [x] Rate limits on login, sign-up and chat (chat costs OpenAI money).
- [x] CORS allow-list. In production: HTTPS via a reverse proxy, security headers, Postgres reachable only from the API.
- [x] Audit log for sign-ups, approvals, role changes, uploads, deletions and ingestion runs.
- [x] No stack traces or secrets in error responses. Request ids appear in logs.
- [x] The existing chat guardrails stay; authentication adds to them, it doesn't replace them.

---

## 9. Testing

- **Test database:** `rag_system_test`. Alembic migrates it once per session, and each test runs in a transaction that is rolled back.
- **Unit:** hashing, JWT (expired, wrong audience, tampered), refresh rotation and reuse detection, API keys, `AccessContext` union of roles.
- **API**, using `httpx.AsyncClient` with a fake `ChatService` and fake ingestion (no network):
  - **sign-up:** pending account → approval → access; rejection; admin can't be requested;
  - **login:** lockout; refresh; logout;
  - **access:** a pending user can't chat (403); an HR user's search filter is exactly `cv`; a technical user asking about resumes gets the no-access reply; uploads into a category the user can't access are rejected (403);
  - **ownership:** user A can't read B's conversation (404);
  - **jobs:** progress and failure recording;
  - **SSE:** stream format.
- **Migration test:** a tiny SQLite manifest and chat DB are migrated and the counts checked.
- **One opt-in live smoke test:** sign in as admin, ask a question, read the history.

---

## 10. Phases

| # | Phase | Delivers |
|---|---|---|
| 1 | **PostgreSQL foundation** | `src/db`, Alembic, models. Manifest, categories, conversations and LangGraph checkpoints moved to Postgres. Migration script run and verified (2,720 files, 11,715 vectors still matching). Existing CLI and Streamlit keep working, now on Postgres. |
| 2 | **API skeleton** | FastAPI app, settings, errors + request ids, CORS, `/health`, DB session dependencies |
| 3 | **Auth + sign-up** | Users, Argon2, JWT access + refresh rotation, sign-up → approval flow, `create_admin`, `seed_roles`, roles and permissions, `AccessContext`, API keys, rate limits, lockout |
| 4 | **Chat API with access control** | Owned conversations, chat endpoints + SSE, `allowed_categories` in the graph, no-access and pending refusals, `user_id` in LangSmith |
| 5 | **Search, categories, index, admin** | `/search`, `/categories`, `/index/stats`, `/admin/*` (requests, users, roles, audit) |
| 6 | **Ingestion API** | Preview, upload, jobs worker, file management, all category-scoped and audited |
| 7 | **Streamlit as API client** | Login, sign-up, pending page, chat over SSE, ingestion limited to the user's categories, admin page; no direct service calls left in `app/` |
| 8 | **Hardening and delivery** | Security headers, upload checks, OpenAPI examples, README, `docker-compose.yml` (Postgres + API + Streamlit) |

Each phase ends with its tests passing. Phase 1 goes first because every later phase depends on the database. It's also the only phase that touches existing data, so it's verified before anything else is built on it.

---

## Progress

**Phase 1, the PostgreSQL foundation, is done (2026-10-19).**

- **Database server:** PostgreSQL 18.6 runs in Docker (`docker compose up -d db`, host port 5433) with `rag_system` and `rag_system_test`. The local PostgreSQL 18 service on 5432 is untouched; to use it instead, change `DATABASE_URL`.
- **Code:** `src/db` (engine + models) and Alembic (revision `0c4fff583656`). The manifest, categories, conversations and LangGraph checkpoints now live in PostgreSQL (`PostgresSaver`).
- **Migration:** run and verified.
  - 2,720 file records: chunk counts match PostgreSQL = SQLite = Pinecone (11,715).
  - 8 conversations, all with readable history; a migrated conversation was continued successfully.
  - 6 categories seeded.
  - Conversations have `user_id = NULL` until phase 3 assigns them to the first admin.
- **Defaults taken for the open questions:** test chats were migrated (they can be deleted later), and specialists may ingest into their own categories (a per-role setting in phase 3).
- **Tests:** 62 passing, including 4 PostgreSQL integration tests.

**Phase 2, the API skeleton, is done (2026-10-19).**

- **App:** a `create_app(settings)` factory in `src/api/main.py`. Settings are stored on `app.state` and read by the dependencies. Docs at `/docs`, schema at `/api/v1/openapi.json`, and both can be switched off.
- **Request ids:** a plain ASGI middleware (`src/api/middleware.py`), safe for streaming. It reuses a well-formed incoming `X-Request-ID` or generates one, returns it on every response, and writes one access-log line per request.
- **Errors:** one envelope for app errors, HTTP errors, validation errors (with field details) and unexpected errors. Unexpected errors return a generic 500 and are logged with their request id; internal details are never returned.
- **CORS:** allow-list from `CORS_ORIGINS`.
- **Dependencies:** `DB` (async SQLAlchemy session) and `AppSettings`.
- **Health:** `/api/v1/health`, and `/api/v1/health/ready` checking the database, schema revision, Pinecone (cached 30 s), BM25, prompts and the OpenAI key; it returns 503 on failure.
- **Windows event loop:** psycopg's async mode needs a selector event loop, which `scripts/run_api.py` sets (`src/api/loop.py`). Linux and Docker need nothing.
- **Port:** the API uses **8010**, because port 8000 on this machine is taken by the `healthlink-api` container from another project.
- **Tests:** 75 in total. The 13 API tests cover the error shapes, request ids, CORS, settings isolation, and readiness against the PostgreSQL test database. Verified live: readiness reported all checks ok against the real database and Pinecone.

**Phase 3, authentication and sign-up, is done (2026-10-19).**

- **Code layout:** framework-independent auth in `src/auth/`: permissions, Argon2id passwords and password rules, tokens and API keys, `AccessContext`, and seeded roles. HTTP pieces in `src/api/`: services, schemas, the `auth`, `me` and `admin` routers, dependencies and the rate limiter.
- **Database:** Alembic revision `902d9e465f81` adds `users`, `roles`, `role_permissions`, `role_categories`, `user_roles`, `signup_requests`, `refresh_tokens`, `api_keys` and `audit_log`, plus the owner foreign key on `conversations`. A naming convention is now used for constraints.
- **Endpoints:** `/auth/signup`, `/auth/signup/roles`, `/auth/token`, `/auth/refresh`, `/auth/logout`, `/auth/me`, `/auth/change-password`, `/me/api-keys` (list / create / revoke), and `/admin/signup-requests` (list / approve / reject).
- **Token design:**
  - Access tokens are JWTs (HS256) with issuer and audience checks.
  - Each token carries the password version, in ms; changing the password voids every existing token.
  - Refresh tokens rotate, with family revocation if a used token comes back.
  - API keys are stored hashed. A key can only narrow access and can't create new keys.
- **Account protection:** lockout after N failures; per-IP and per-username rate limits (in memory; needs Redis or PostgreSQL once there are several instances); constant-time handling of unknown users; the same error for a wrong password and an unknown user.
- **Scripts:** `seed_roles` and `create_admin` (`--promote`, `--reset-password`, `--password-stdin`, which strips a PowerShell BOM). The first admin takes ownership of the 8 migrated conversations.
- **Main database:** roles are seeded (admin + 6 specialists). **No admin exists yet: run `create_admin`.**
- **Tests:** 113 in total, 37 of them new: 14 unit tests, plus 23 API tests on PostgreSQL covering sign-up, approval, rejection, permissions, lockout, rate limits, refresh reuse, logout, password change, disabled accounts and API keys. Also verified live against a running server on the test database.

**Phase 4, the chat API with access control, is done (2026-10-19).**

- **Graph:** `allowed_categories` is a per-turn input, sent on every turn so access never carries over in the checkpoint. `None` means unrestricted (admin, CLI, the current Streamlit app).
  - `analyze` narrows the router's pick to the allowed categories and records the rest as `denied_categories`.
  - `search_scope()` is the single rule for the Pinecone filter. "Search everything" means everything the user may read, and the second retry widens only that far. An empty scope is never searched; it can't fall back to "all".
  - New refusals: `prompts/guardrails/refuse_no_access.yaml` (the question is only about categories the user can't read; it lists the ones they can) and `refuse_pending.yaml` (no categories at all; no model calls are made).
  - The answer prompt and the off-topic reply describe only the user's categories. Web search counts as a resume question whenever the scope is `cv` only.
- **Service:** `ask(..., user_id, allowed_categories)`. `user_id` is in the LangSmith metadata. Owned conversations come from `create_conversation`; an untitled one is named after its first question.
- **Endpoints:** `/chat/conversations` (list / create), `/chat/conversations/{id}` (detail with sources / rename / delete), `.../messages` (JSON) and `.../messages/stream` (SSE through FastAPI's `EventSourceResponse`, which adds keep-alive pings).
  - Someone else's conversation returns 404, admins included.
  - Asking needs `chat`. Reading your own history needs only an active account, so it stays visible after a role change, as section 2 says.
- **Turn runner** (`src/api/services/chat.py`):
  - Each turn runs in a worker thread. A client disconnect doesn't stop it, so the answer is still saved.
  - One turn at a time per conversation (`409 turn_in_progress`); a conversation can't be deleted mid-answer either.
  - `RATE_LIMIT_CHAT` (30/minute per user).
  - Failures return `502 chat_failed` with the request id, never the internal error.
- **Tests:** 134 in total, 21 of them new.
  - 9 graph and service tests (no database), plus 1 prompt check.
  - 12 API tests on PostgreSQL with fake models: HR filter exactly `cv`; no-access reply; admin unrestricted; API key narrowing; ownership on every endpoint; history, rename and delete; SSE format; error hiding; rate limit; one turn at a time.
- **Verified live** against a server on the test database with the real models and Pinecone:
  - An HR specialist's resume question streamed 284 tokens with 5 `cv` sources; the first token came after about 6 s.
  - The A350 question got the no-access reply in 1.5 s without searching.
  - A client that dropped mid-stream didn't stop the turn.

Not changed yet: the Streamlit app and `scripts/chat` still call `ChatService` directly and unrestricted. Phase 7 moves the app onto the API.

**Phase 5, search, categories, index stats and administration, is done (2026-10-19).**

- **`POST /search`** (`search`): hybrid search plus rerank through one shared `HybridSearcher`.
  - The scope is the caller's categories by default. Explicit categories must all be readable (403 `category_forbidden`) and known (422).
  - Resume-only searches use `CV_ALPHA`. `RATE_LIMIT_SEARCH` is 60/minute per user. Results carry hybrid and rerank scores plus document metadata.
- **`/categories`:** the list shows only readable categories. Create and edit need `manage_categories`; folders, loader and chunk sizes are validated, and changes are audited.
  - The registry cache is cleared on every change, and `ChatNodes.registry` now reads the live registry, so new categories reach the chat without a restart.
- **`/index/stats`:** per-category files, failed files, chunks, tokens and last ingestion from `ingested_files`, with zeros for empty categories. Also BM25's fit time and the embedding model.
  - Pinecone's index-wide totals are shown only to callers who see every category, because they would reveal other categories' sizes. A Pinecone outage degrades to `available: false`.
- **`/admin`:** users (list with filters and pagination, create, view effective access, edit name, status, roles and unlock), roles (CRUD), and the audit log (filters, prefix match on actions).
  - Activating a pending user approves their sign-up request; disabling signs them out everywhere.
- **Anti-escalation rules**, in `AccessContext.covers`:
  - Nobody can grant, revoke, edit or build a role beyond their own access, or manage a user with more access than they have. Sign-up approval now applies the same check.
  - Admins can't change their own status or roles.
  - A guard refuses any change that would leave no active admin.
  - System roles allow only description edits; roles still held can't be deleted.
  - Requestable roles are limited to the specialist permissions.
- **Tests:** 157 in total, 23 new on PostgreSQL with a recording searcher and fake Pinecone stats.
- **Verified live** with real Pinecone on the test database:
  - The HR search was scoped to `cv` with alpha 0.5, 30 candidates re-ranked to 5.
  - HR asking for `banking` got 403.
  - The admin search was unrestricted.
  - Admin stats showed 11,715 vectors at 768D; HR stats had no Pinecone block.

**Phase 6, the ingestion API, is done (2026-10-19).**

- **Database:** Alembic revision `2545eb01a50b` adds the `jobs` table. It is applied to both `rag_system` and the test database.
- **Worker** (`src/api/services/jobs.py`): one in-process thread runs jobs one at a time. It's started at startup, or on first use.
  - Progress is written to the job row at most about once a second, plus every stage change and the final count.
  - A finished job stores the `IngestReport`. Its lists are capped at 200 entries, with the full counts kept, plus the estimated cost.
  - On startup, `running` jobs are marked failed ("interrupted") and `queued` jobs are re-queued.
  - The real pipeline sits behind `IngestBackend` (run / preview / delete). It and the worker are app dependencies, so tests replace them.
- **Endpoints:** `/ingest/preview`, `/ingest/upload` (202 + job), `/ingest/run` (`run_reindex`, including `dry_run`), `/ingest/jobs` (creator or `run_reindex`), `/ingest/files` (paginated, scoped), `/ingest/files/reingest` (job, forced) and `DELETE /ingest/files` (503 `index_unavailable` if Pinecone fails).
- **Checks** (`src/api/services/ingest.py`):
  - Uploads: extension allow-list, `MAX_UPLOAD_MB` and `MAX_UPLOAD_FILES`, `safe_filename`, ignored names, and content signatures (`%PDF-`, zip for DOCX/PPTX, no NUL bytes in HTML/MD). Everything is checked before anything is saved; duplicate names are rejected.
  - Paths: `rel_path` is normalised and confined to `DATA_DIR` (no absolute paths, drive letters or `..`).
  - Categories: the category comes from the manifest, or from the folder for re-ingests, and must be one the caller can access.
- **Audit:** `ingest.uploaded`, `ingest.run`, `ingest.reingest`, `ingest.file_deleted`.
- **Tests:** 188 in total, 31 new: 14 unit tests (upload checks, path traversal, report trimming, options) and 17 API tests on PostgreSQL with a fake pipeline and a real worker thread. They cover preview, all-or-nothing uploads, job progress and reports, failures, visibility, `run` permissions, restart recovery, scoped file lists, re-ingest, deletes and an unreachable index.
- **Verified live** on the test database, with nothing written to Pinecone:
  - A real PPTX preview gave 3 chunks with slide numbers in 0.9 s.
  - An aviation specialist was refused banking (403) and `/ingest/run` (403).
  - An admin dry-run job over aviation went queued → discover → prepare 37/37 → succeeded, reporting 119 chunks, 30,397 tokens and $0.0006.

**Phase 7, Streamlit as an API client, is done (2026-10-19).**

- **`app/api_client.py`:** a plain httpx client with no Streamlit imports, covering every endpoint.
  - On a 401 it refreshes the token once (the refresh token rotates) and retries, streams included. If renewal fails it clears the tokens, so the app returns to sign-in.
  - It parses SSE (`parse_sse`) and turns error envelopes into `ApiError`, including validation details.
- **`app/shared.py`:** one shared connection pool, a per-session client (tokens in `st.session_state`), `call()` / `show_error()` (which recognise an API that isn't running), and source rendering.
  - The app no longer imports anything from `src/`: `location` moved into the app.
- **`app/streamlit_app.py`:** loads `/auth/me` on every rerun and builds the pages from the user's status and permissions. Disabled or rejected accounts are signed out with the API's message.
- **New pages:** `login`, `signup` (requestable roles), `pending`, `admin` (sign-up requests, users, roles, audit; tabs by permission) and `account` (profile, password change, API keys).
- **Rewritten pages:**
  - `chat`: SSE streaming, own conversations, examples for the user's categories, and the web toggle from the new `GET /chat/options`.
  - `ingestion`: jobs with a polled progress bar and reports; tabs by permission; a *Full run* tab for `run_reindex`, dry-run by default; a *Jobs* tab.
- **Requirements:** `httpx` declared, `fastapi>=0.146` (for `fastapi.sse`).
- **Tests:** 200 in total, 12 new.
  - 6 client tests against the real app through `TestClient` and PostgreSQL: sign-up → approval, error envelopes, token refresh and reuse detection, chat with streaming (including refresh mid-stream), logout.
  - 6 Streamlit `AppTest` tests with a fake client: sign-in → chat → a streamed answer; the pending page; a disabled account; ingestion tabs by role; admin pages rendering.
- **Verified end to end:** `AppTest` drove the real app against the real API on the test database, with real OpenAI and Pinecone.
  - Sign-in, then a resume question answered in 16 s with citations; the conversation appeared, auto-titled, in the sidebar.
  - The ingestion tabs matched the HR role, and the Account page loaded.
  - `streamlit run` started headless and answered `/_stcore/health` with 200.

`scripts/chat.py` still uses `ChatService` directly, as an operator tool on the server.

**Phase 8, hardening and delivery, is done (2026-10-19). All eight phases are complete.**

- **Security headers** (`SecurityHeadersMiddleware`) on every response, errors and 413s included: `nosniff`, `X-Frame-Options: DENY`, `no-referrer`, COOP, Permissions-Policy, and CSP `default-src 'none'`. The CSP is relaxed only on `/docs`, for Swagger UI's CDN assets. `Cache-Control: no-store` applies under `/api`, and HSTS when `ENVIRONMENT=production`.
- **Body limits** (`BodySizeLimitMiddleware`): 1 MB generally, `MAX_REQUEST_MB` (100) for `/ingest/preview` and `/ingest/upload`. Checked on Content-Length, and counted as bytes arrive for chunked bodies. `BodyTooLarge` is an `HTTPException`, so FastAPI's body parsing passes it through to the standard 413 envelope.
- **Production checks** (`check_production`): `CORS_ORIGINS=*` is refused; enabled docs or a non-https `API_BASE_URL` log a warning.
- **OpenAPI:** tag descriptions, an error-shape note, and request examples on the main input schemas.
- **Delivery:**
  - `Dockerfile`: Python 3.12 slim, Tesseract and libgomp, runs as non-root user `app`, one uvicorn worker.
  - `.dockerignore`: `.env`, `data/`, `artifacts/` and tests stay out of the image.
  - `docker-compose.yml`, profile `app`: `migrate` (Alembic plus seeds, one-shot) → `api` (health-checked) → `ui` (health-checked; only `API_BASE_URL`, no secrets). `DATABASE_URL` is rewritten to the `db` service, `data/` and `artifacts/` are mounted, and ports are bound to `127.0.0.1` (`API_PORT`, `UI_PORT`). `docker compose up -d db` is unchanged.
- **Requirements:** `pymupdf-layout` (it was installed but not declared).
- **README:** "Running in Docker and in production" (commands plus a production checklist). Also fixed the outdated Categories and Layout sections.
- **Tests:** 206 in total, 6 new: headers on API, docs and error responses; HSTS only in production; wildcard CORS refused; 413 by Content-Length and by chunked count; uploads allowed above 1 MB; OpenAPI examples and tags.
- **Verified live:**
  - The image built (1.62 GB).
  - The stack started on ports 8020/8520: `migrate` exited cleanly (schema current, seeds already present), `api` and `ui` became healthy.
  - `/health/ready` passed all six checks, including Pinecone at 768D and BM25.
  - Security headers were present; Tesseract 5.5 and the PDF layout model are in the image; it runs as non-root.
  - The UI container reached `http://api:8010` and holds no secrets.
  - The app containers were stopped afterwards; `db` and `adminer` were left running.

**Feature: chat attachments (2026-10-19).** A user can attach files to a conversation and ask about them together with the knowledge base.

- **Code:** `src/chat/attachments.py` (`AttachmentService`). Files are parsed with the ingestion pipeline and embedded into the Pinecone namespace `attachments`, with `thread_id` metadata and per-attachment chunk IDs. They're recorded in `chat_attachments` (Alembic `66b331c511fb`).
- **Graph:**
  - attachment names are a per-turn input and are passed to the guard, analyze and answer prompts (`analyze` v3, `answer` v3);
  - `retrieve` puts attachment passages first; small files (≤ `ATTACHMENT_FULL_CONTEXT_TOKENS`) are pinned and skip grading, larger ones are searched;
  - a question about unreadable categories is answered from the attachments, but those categories are never searched.
- **API:** `GET/POST /chat/conversations/{id}/attachments` and `DELETE …/{attachment_id}`, owner-only, with the ingestion upload checks. Sources have `kind: "attachment"`. Deleting a conversation removes its vectors.
- **App:** `st.chat_input(accept_file="multiple")`, a strip of attached files with remove buttons, and an "attached" badge on sources. Streamlit ≥ 1.43.
- **Tests:** 224 in total, 18 new (service, graph, API, UI).
- **Verified live** on the test database:
  - A memo attached in the app answered a question comparing it with ZX Bank's Agriculture Loan documents, with the memo cited as [1] and the bank PDFs as [2][3].
  - A 5,208-token PDF was searched rather than pinned: "+ 5 from attached files", re-rank 0.995.
  - Deleting the conversation took the `attachments` namespace from 13 vectors to 0.

**Possible next steps** (not started):
- a "stay signed in" cookie for the UI;
- shared rate limits, job queue and turn slots in Redis or PostgreSQL, to run several API instances;
- email verification and notifications for sign-ups;
- a CI pipeline running the test suite against a PostgreSQL service.

## 11. Open questions (answered by default; change any time)

1. **PostgreSQL credentials:** run the three SQL lines in section 6 (or tell me the user and database names you prefer), then put `DATABASE_URL` in `.env`. I won't need the `postgres` superuser password.
2. **Existing test chats** in `chat.db`: migrate them to Postgres under the admin account, or drop them?
3. **Specialist ingestion:** keep the default that specialists can upload and ingest into their own categories, or make ingestion admin-only?

# API reference

The REST API serves the web app and any other client. Interactive documentation, where you can try every endpoint, is at **http://localhost:8010/docs** (Swagger UI). The machine-readable schema is at `/api/v1/openapi.json`.

![Swagger UI](images/17-api-docs.png)

**Contents:** [Basics](#basics) · [Authentication](#authentication) · [Endpoints](#endpoints) · [Streaming](#streaming-answers-server-sent-events) · [Errors](#errors) · [Examples](#worked-examples-powershell)

---

## Basics

| Item | Value |
|---|---|
| Base URL | `http://localhost:8010/api/v1` (port from `API_BASE_URL`) |
| Format | JSON in and out; multipart for file uploads; Server-Sent Events for streamed answers |
| Authentication | `Authorization: Bearer <access token>`, or `X-API-Key: <key>` |
| Request IDs | Every response has an `X-Request-ID` header; quote it when reporting a problem |
| Limits | Request bodies up to 1 MB (uploads: `MAX_REQUEST_MB`, 100 MB); per-user rate limits on sign-in, sign-up, chat and search |

## Authentication

```mermaid
sequenceDiagram
    participant U as Client
    participant A as API
    U->>A: POST /auth/signup (username, email, password, requested_role)
    A-->>U: 201 status=pending
    Note over A: an admin approves the request
    U->>A: POST /auth/token (form: username, password)
    A-->>U: access_token (30 min) + refresh_token (7 days)
    U->>A: GET /chat/conversations  [Authorization: Bearer …]
    U->>A: POST /auth/refresh (refresh_token)
    A-->>U: new access_token + new refresh_token
```

- **Signing in.** `POST /auth/token` takes form fields `username` (or the email) and `password`, and returns a 30-minute access token and a 7-day refresh token.
- **Refresh tokens rotate.** Each one works once. Reusing an old one revokes that whole sign-in (`token_reused`), which protects against stolen tokens.
- **Changing the password** (`/auth/change-password`) signs you out everywhere.
- **API keys** (`POST /me/api-keys`) are for scripts. The key is shown once; send it as `X-API-Key`. It can be limited to some of your categories and given an expiry date.
- **In Swagger UI**, click **Authorize** and sign in with a username and password, or paste an API key.

## Endpoints

"Needs" is the permission required (see the [User guide](user-guide.md#roles-at-a-glance)). Category-scoped endpoints also check that the category is one of yours.

### Auth and account

| Method | Path | Needs | Purpose |
|---|---|---|---|
| GET | `/auth/signup/roles` | public | Roles you can request |
| POST | `/auth/signup` | public | Create an account and request a role |
| POST | `/auth/token` | public | Sign in |
| POST | `/auth/refresh` | refresh token | New token pair |
| POST | `/auth/logout` | refresh token | End this sign-in |
| GET | `/auth/me` | signed in | Profile, status, roles, permissions, categories |
| POST | `/auth/change-password` | signed in | Change password (signs out everywhere) |
| GET / POST | `/me/api-keys` | active | List / create your API keys |
| DELETE | `/me/api-keys/{id}` | active | Revoke a key |

### Chat

| Method | Path | Needs | Purpose |
|---|---|---|---|
| GET | `/chat/options` | active | Whether web search is available; question length limit |
| GET / POST | `/chat/conversations` | active / `chat` | Your conversations, newest first / start one (optional `title`) |
| GET / PATCH / DELETE | `/chat/conversations/{id}` | owner | Messages with their sources / rename / delete |
| POST | `/chat/conversations/{id}/messages` | owner + `chat` | Ask (`content`, `allow_web`); returns the whole answer |
| POST | `/chat/conversations/{id}/messages/stream` | owner + `chat` | Ask; the answer streams as Server-Sent Events |
| GET | `/chat/conversations/{id}/attachments` | owner | Files attached to the conversation |
| POST | `/chat/conversations/{id}/attachments` | owner + `chat` | Multipart `file`: attach a file; later answers in this conversation use it (`201`) |
| DELETE | `/chat/conversations/{id}/attachments/{attachment_id}` | owner | Remove an attachment and its vectors |

- Answers search **only your categories**. A question about another category gets a fixed "no access" reply.
- **Attachments** are private to their conversation; they are never added to the knowledge base.
  - Small files (up to `ATTACHMENT_FULL_CONTEXT_TOKENS`, 3,000 tokens in total) go to the answer whole; larger ones are searched.
  - Their sources have `"kind": "attachment"`.
  - Limits: `ATTACHMENT_MAX_MB` (10) per file and `ATTACHMENTS_PER_CONVERSATION` (5). The same type and content checks as ingestion uploads apply.
  - `GET /chat/conversations/{id}` also lists the attachments.
- Conversations are private: anyone else, admins included, gets `404`.
- One question at a time per conversation (`409 turn_in_progress`). Limited by `RATE_LIMIT_CHAT` (30 per minute).

### Search and catalogue

| Method | Path | Needs | Purpose |
|---|---|---|---|
| POST | `/search` | `search` | Hybrid search + re-rank. Body: `query`, optional `categories`, `top_k`, `alpha`, `rerank` |
| GET | `/categories` | active | Categories you can access |
| POST | `/categories` | `manage_categories` | Create a category (`slug`, `folders`, `description`, optional `loader`, chunk sizes) |
| PATCH | `/categories/{slug}` | `manage_categories` | Edit a category |
| GET | `/index/stats` | active | Files, chunks and tokens per category; Pinecone totals for admins only |

### Ingestion

| Method | Path | Needs | Purpose |
|---|---|---|---|
| POST | `/ingest/preview` | `ingest` + category | Multipart `category` + `file`; returns the chunks; saves nothing |
| POST | `/ingest/upload` | `ingest` + category | Multipart `category` + `files`; saves and ingests as a job (`202`) |
| POST | `/ingest/run` | `run_reindex` | Job over the data folder: `categories`, `force`, `prune`, `refit_sparse`, `dry_run` |
| GET | `/ingest/jobs`, `/ingest/jobs/{id}` | creator (`run_reindex` sees all) | Status, stage, progress, report |
| GET | `/ingest/files` | `manage_files` | Ingested files in your categories (filters `category`, `status`, `q`; `limit`/`offset`) |
| POST | `/ingest/files/reingest` | `manage_files` + category | Body `{"rel_path": "ZX Bank/Loans.pdf"}`; re-ingest as a job |
| DELETE | `/ingest/files?rel_path=…` | `manage_files` + category | Remove a file's vectors; `&remove_from_disk=true` also deletes the file |

- **Uploads:**
  - supported extensions only, at most 25 MB per file and 20 files per request;
  - the content must match the type (`%PDF` for PDFs, a zip for DOCX/PPTX, text for HTML/MD);
  - every file is checked before any is saved.
- **Paths:** `rel_path` is relative to `DATA_DIR`. Absolute paths, drive letters and `..` are refused.
- **Jobs** run one at a time.

### Administration

| Method | Path | Needs | Purpose |
|---|---|---|---|
| GET | `/admin/signup-requests` | `manage_users` | Requests (`status`: pending, approved, rejected, all) |
| POST | `/admin/signup-requests/{id}/approve` | `manage_users` | Approve, with optional `roles` and `note` |
| POST | `/admin/signup-requests/{id}/reject` | `manage_users` | Reject, with a `note` |
| GET / POST | `/admin/users` | `manage_users` | List (filters `status`, `role`, `q`) / create an active user |
| GET / PATCH | `/admin/users/{id}` | `manage_users` | Effective access / change name, `status`, `roles`, `unlock` |
| GET / POST | `/admin/roles` | `manage_roles` | List / create roles |
| GET / PATCH / DELETE | `/admin/roles/{id}` | `manage_roles` | View / edit / delete a role |
| GET | `/admin/audit` | `view_audit` | Audit log (filters `user_id`, `action`, `since`, `until`) |

Nobody can grant or edit access beyond their own, admins can't change their own status or roles, and system roles can't be deleted.

### Health

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/health/ready` | PostgreSQL (and schema version), Pinecone, BM25, prompts, OpenAI key; `503` with the failing checks |

## Streaming answers (Server-Sent Events)

`POST /chat/conversations/{id}/messages/stream` responds with `text/event-stream`. Each event has a JSON `data` payload:

| Event | Data | When |
|---|---|---|
| `status` | `{"text": "Re-ranked 30 candidates → top 8 passages"}` | Progress steps |
| `token` | `{"text": "ZX Bank offers"}` | Pieces of the answer |
| `done` | `{"conversation", "answer", "sources", "route", "question"}` | Always last on success |
| `error` | `{"code", "message", "request_id"}` | Last on failure |

Refusals (no access, off-topic) arrive only in `done`, with no `token` events. Keep-alive comments (`: ping`) are sent during long pauses. If the client disconnects, the answer still finishes and is saved.

```
event: status
data: {"text": "Understood as: What loans does ZX Bank offer for farmers? (banking)"}

event: token
data: {"text": "ZX Bank offers specialized Agriculture Loans"}

event: done
data: {"conversation": {"id": "…", "title": "ZX Bank Farmer Loan Options", …}, "answer": "…", "sources": [{"tag": "1", "kind": "document", "source_file": "ZX Bank Agriculture Loan.pdf", "page_start": 1, "page_end": 2, …}], …}
```

## Errors

Every error has the same shape:

```json
{"error": {"code": "category_forbidden", "message": "You can't access these categories: banking", "request_id": "8f2c…"}}
```

| Status | Typical codes |
|---|---|
| 400 | `bad_request`, `wrong_password` |
| 401 | `unauthorized`, `token_reused`, `account_locked` |
| 403 | `forbidden`, `pending_approval`, `missing_permission`, `category_forbidden`, `account_disabled`, `exceeds_own_access`, `self_change` |
| 404 | `not_found` (also returned for things that aren't yours) |
| 409 | `conflict`, `turn_in_progress`, `role_in_use`, `last_admin` |
| 413 / 415 | `payload_too_large`, `file_too_large`; `unsupported_file_type`, `content_mismatch` |
| 422 | `validation_error` (with `details` per field), `weak_password`, `invalid_role`, `invalid_category`, `invalid_path`, `attachment_rejected` (unreadable file or attachment limit) |
| 429 | `rate_limited` (with `Retry-After`) |
| 502 / 503 | `chat_failed`; `index_unavailable`, `attachment_failed`, `service_unavailable` |

No stack traces or internal details are ever returned; they're in the server log under the request ID.

## Worked examples (PowerShell)

```powershell
$api = "http://localhost:8010/api/v1"

# Sign up, then (after approval) sign in
$body = @{ username="recruiter1"; email="recruiter1@example.com"; password="Recruit3r-pass!";
           requested_role="hr_specialist"; reason="Hiring" } | ConvertTo-Json
Invoke-RestMethod -Method Post "$api/auth/signup" -ContentType "application/json" -Body $body
$user = Invoke-RestMethod -Method Post "$api/auth/token" -Body @{ username="recruiter1"; password="Recruit3r-pass!" }
$h = @{ Authorization = "Bearer $($user.access_token)" }
Invoke-RestMethod "$api/auth/me" -Headers $h

# Approve as admin
$admin = Invoke-RestMethod -Method Post "$api/auth/token" -Body @{ username="admin"; password="<admin password>" }
$ah = @{ Authorization = "Bearer $($admin.access_token)" }
$req = (Invoke-RestMethod "$api/admin/signup-requests" -Headers $ah)[0]
Invoke-RestMethod -Method Post "$api/admin/signup-requests/$($req.id)/approve" -Headers $ah -ContentType "application/json" -Body '{}'

# Ask a question (whole answer as JSON)
$conv = Invoke-RestMethod -Method Post "$api/chat/conversations" -Headers $h -ContentType "application/json" -Body '{}'
$ask = @{ content = "Find candidates with Python and machine learning experience" } | ConvertTo-Json
$answer = Invoke-RestMethod -Method Post "$api/chat/conversations/$($conv.id)/messages" -Headers $h -ContentType "application/json" -Body $ask
$answer.answer; $answer.sources | Select-Object tag, category, source_file

# Stream an answer
'{"content":"Which of them know SQL?"}' | Set-Content -Encoding ascii question.json
curl.exe -N -X POST "$api/chat/conversations/$($conv.id)/messages/stream" -H "Authorization: Bearer $($user.access_token)" -H "Content-Type: application/json" --data-binary "@question.json"

# Attach a file to the conversation, then ask about it together with the documents
curl.exe -s -H "Authorization: Bearer $($user.access_token)" -F "file=@C:\docs\outreach-plan.md" "$api/chat/conversations/$($conv.id)/attachments"
$ask = @{ content = "Does the attached plan match our Agriculture Loan rules?" } | ConvertTo-Json
(Invoke-RestMethod -Method Post "$api/chat/conversations/$($conv.id)/messages" -Headers $h -ContentType "application/json" -Body $ask).sources | Select-Object tag, kind, source_file

# Search directly
Invoke-RestMethod -Method Post "$api/search" -Headers $h -ContentType "application/json" -Body '{"query":"python developer","top_k":5}'

# Upload files and follow the ingestion job
$job = curl.exe -s -H "Authorization: Bearer $($user.access_token)" -F category=cv -F "files=@C:\docs\resume.pdf" "$api/ingest/upload" | ConvertFrom-Json
Invoke-RestMethod "$api/ingest/jobs/$($job.id)" -Headers $h          # queued -> running -> succeeded

# Use an API key instead of a token
$key = Invoke-RestMethod -Method Post "$api/me/api-keys" -Headers $h -ContentType "application/json" -Body '{"name":"script"}'
Invoke-RestMethod "$api/auth/me" -Headers @{ "X-API-Key" = $key.key }
```

PowerShell treats error responses as exceptions. To see the API's message: `try { Invoke-RestMethod ... } catch { $_.ErrorDetails.Message }`.

**Python clients** can reuse `app/api_client.py`. It handles token refresh, streaming and errors:

```python
from app.api_client import ApiClient

api = ApiClient("http://localhost:8010", tokens={})
api.login("recruiter1", "Recruit3r-pass!")
conversation = api.create_conversation()
for event, data in api.ask_stream(conversation["id"], "Find Python developers"):
    if event == "token":
        print(data["text"], end="", flush=True)
```

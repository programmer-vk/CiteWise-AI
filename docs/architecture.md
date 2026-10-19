# Architecture

This document explains how the system is built and why: the ingestion pipeline, retrieval, the chat agent, the security model, the data model, and the decisions behind each.

**Contents:**
1. [System overview](#1-system-overview)
2. [Ingestion pipeline](#2-ingestion-pipeline)
3. [Retrieval](#3-retrieval-hybrid-search-and-re-ranking)
4. [The chat agent](#4-the-chat-agent-langgraph)
5. [Guardrails](#5-guardrails)
6. [API and security model](#6-api-and-security-model)
7. [Data model](#7-data-model)
8. [Background jobs](#8-background-jobs)
9. [Observability](#9-observability)
10. [Key design decisions](#10-key-design-decisions)
11. [Limits and next steps](#11-known-limits-and-next-steps)

---

## 1. System overview

```mermaid
flowchart TB
    subgraph Clients
        UI[Streamlit app<br/>app/]
        SCR[Scripts and integrations<br/>API keys]
    end
    subgraph API["FastAPI (src/api)"]
        MW[Middleware: request ids, security headers,<br/>body limits, CORS]
        AUTH[Auth: JWT / API key → AccessContext]
        R[Routers: auth · chat · search · categories ·<br/>ingest · admin · health]
        W[Ingestion job worker<br/>one thread]
    end
    subgraph Core
        CHAT[ChatService<br/>LangGraph agent · src/chat]
        SEARCH[HybridSearcher + reranker<br/>src/retrieval]
        ING[Ingestion pipeline<br/>src/ingestion]
    end
    PG[(PostgreSQL<br/>users, roles, categories,<br/>manifest, conversations,<br/>checkpoints, jobs, audit)]
    PC[(Pinecone<br/>hybrid index)]
    OAI[OpenAI]
    LS[LangSmith]
    TAV[Tavily]
    FS[(data/ files<br/>artifacts/ BM25 + chunk cache)]

    UI -->|HTTP JSON + SSE| MW
    SCR --> MW
    MW --> AUTH --> R
    R --> CHAT & SEARCH
    R --> W --> ING
    CHAT --> SEARCH
    CHAT --> OAI & TAV
    SEARCH --> PC & OAI
    ING --> PC & OAI & FS
    R & CHAT & ING --> PG
    CHAT & ING -.traces.-> LS
```

| Layer | Code | Responsibility |
|---|---|---|
| Web app | `app/` | Pages chosen by permission; talks **only** to the API (`app/api_client.py`) |
| API | `src/api/` | HTTP, authentication, authorisation, validation, rate limits, audit, jobs |
| Auth domain | `src/auth/` | Passwords, tokens and API keys, roles, `AccessContext` (framework-independent) |
| Chat | `src/chat/` | LangGraph agent, memory, guardrails, web-search tool |
| Retrieval | `src/retrieval/` | Hybrid query and re-ranking |
| Ingestion | `src/ingestion/` | Discover → load → clean → chunk → embed → upsert, plus the manifest |
| Storage | `src/db/`, `migrations/` | SQLAlchemy models, Alembic migrations |
| Configuration | `config/`, `prompts/` | Settings from `.env`; categories; every LLM prompt as YAML |

The same core services are used by the API, the CLI scripts (`scripts/`) and the tests. The API wraps them; it doesn't duplicate them.

## 2. Ingestion pipeline

```mermaid
flowchart LR
    D[discover<br/>folder → category,<br/>SHA-256 per file] --> M{changed?<br/>manifest}
    M -- unchanged --> SKIP[skip]
    M -- new/changed --> L[load<br/>per-type loader,<br/>OCR if needed]
    L --> CL[clean<br/>whitespace, headers/footers]
    CL --> CH[chunk<br/>strategy per type]
    CH --> H[contextual header<br/>category · title › section]
    H --> E[embed<br/>dense 768-D + BM25 sparse]
    E --> U[upsert<br/>batches, deterministic ids]
    U --> MF[manifest<br/>chunk ids, status]
    U --> ST[delete stale vectors<br/>of the previous version]
```

**Discovery and change detection.** Each folder under `data/` maps to a category, stored in PostgreSQL. Every file is hashed. The `ingested_files` table (the *manifest*) stores each file's hash and the IDs of its chunks, so:

- unchanged files are skipped, which makes re-runs cheap;
- changed files are re-embedded, and their stale vectors deleted afterwards (Pinecone serverless can't delete by metadata, so the IDs are needed);
- deleted files are pruned with `--prune`.

**Loaders.** One per format:

| Format | Loader |
|---|---|
| PDF | PyMuPDF to Markdown with a layout model for headings and tables; Tesseract OCR for pages without text |
| DOCX | mammoth / python-docx, with heading styles turned into Markdown headings |
| PPTX | python-pptx: titles, bullets, tables and speaker notes |
| HTML | BeautifulSoup, with navigation, scripts and footers removed |
| Markdown | Read directly |
| Resumes | A dedicated loader that finds Summary, Experience, Skills and similar sections |

**Chunking: structure first, size second.** Documents are split on their headings, and only sections that are still too long are split by tokens (about 500 tokens with 60 overlap). Each type has its own strategy:

| Type | Strategy | Why |
|---|---|---|
| Bank PDFs, university DOCX, web pages, Markdown | Heading-aware split, then token split; tables are never split mid-row (the header row is repeated) | Keeps each chunk about one topic |
| Airline decks (PPTX) | One slide per chunk; tiny neighbouring slides merged | A slide is a natural unit, and citations point to slide numbers |
| Resumes | A **summary chunk** (role, skills) plus one chunk per section | The summary answers "find candidates with X", the sections answer detail questions |

**Contextual headers.** Before embedding, every chunk is prefixed with `[category] Document title > Section`. A chunk such as "Eligibility: individual farmers…" then still says *which* product it belongs to. This is a cheap form of contextual retrieval that measurably improves recall.

**Embeddings.**

- **Dense:** OpenAI `text-embedding-3-small` reduced to **768 dimensions**. It supports Matryoshka truncation, so about half the storage keeps nearly all the quality.
- **Sparse:** **BM25**, fitted on the whole corpus and saved to `artifacts/bm25_params.json`. It catches exact terms dense vectors miss: product names, skill keywords, codes.

**Pinecone.** One serverless index with the `dotproduct` metric, which hybrid records require. Each record is `{id, values, sparse_values, metadata}`; the ID is `category:file_id:chunk_index`, so re-upserting overwrites rather than duplicates. Metadata holds the text, category, file, title, section, page or slide range, chunk type and resume fields. Categories are separated by a metadata filter, so one query can span several.

**Result on the sample corpus:** 2,720 files → 11,715 chunks, about 3.5 million tokens, about $0.07, with 0 failures.

| Category | Files | Chunks |
|---|---:|---:|
| cv | 2,484 | 10,970 |
| banking | 71 | 205 |
| education | 40 | 172 |
| technical | 38 | 134 |
| aviation | 37 | 119 |
| automotive | 50 | 115 |

Parsed chunks are cached in `artifacts/chunk_cache/`, so re-runs and BM25 refits don't re-parse files.

## 3. Retrieval: hybrid search and re-ranking

```mermaid
flowchart LR
    Q[question] --> DE[dense query vector × α]
    Q --> SP[BM25 sparse vector × 1-α]
    DE & SP --> PQ[Pinecone query<br/>filter: category ∈ allowed]
    PQ --> C30[30 candidates]
    C30 --> RR[cross-encoder re-rank<br/>bge-reranker-v2-m3]
    RR --> T8[top 8 passages]
```

- **Hybrid scoring.** Scaling the dense vector by `α` and the sparse one by `1-α` gives a single dotproduct score. `α` is 0.7 by default, and **0.5 for resumes**, where exact skill keywords matter more.
- **Re-ranking.** Pinecone's hosted cross-encoder reads the question together with each of the 30 candidates and re-orders them; the top 8 continue. If the re-ranker fails, the hybrid order is used.

  Measured on 39 questions (`eval/retrieval_questions.yaml`):

  | Metric | Hybrid only | Re-ranked |
  |---|---|---|
  | hit@1 | 0.90 | 0.92 |
  | hit@3 | 0.97 | 1.00 |
  | MRR | 0.94 | 0.96 |

  The gain comes almost entirely from resumes.
- **Access filter.** The category filter is always limited to what the caller may read (see §6). It is applied *inside* the Pinecone query, so passages from other categories are never even retrieved.

## 4. The chat agent (LangGraph)

```mermaid
flowchart TB
    S((start)) --> G[guard<br/>injection pre-check + LLM topic check]
    S --> AN[analyze<br/>standalone question, route, categories<br/>∩ user's categories]
    G & AN --> GATE{gate}
    GATE -- blocked / no access --> REF[refuse<br/>fixed reply from prompts/guardrails]
    GATE -- documents --> RET[retrieve<br/>hybrid + re-rank]
    GATE -- web --> WEB[web_search<br/>Tavily]
    GATE -- about the conversation --> GEN
    RET --> GR[grade<br/>LLM keeps relevant passages]
    GR -- relevant --> GEN[generate<br/>cited answer, streamed]
    GR -- none, retries left --> RW[rewrite query] --> RET
    GR -- none, no retries --> WEB
    WEB --> GEN
    GEN --> SUM{long chat?}
    SUM -- yes --> SM[summarize] --> E((end))
    SUM -- no --> E
    REF --> E
```

| Node | What it does |
|---|---|
| **guard** and **analyze** | Run **in parallel**, so the guardrail adds no delay. `analyze` makes one structured LLM call that rewrites follow-ups into standalone questions ("what about his education?" becomes a full question), routes to documents, web or conversation, and picks categories. |
| **Access** | The categories picked are intersected with the user's `allowed_categories`. If the question is *only* about categories the user can't read, the graph goes straight to **refuse** with a "no access" reply listing what they can read. |
| **grade** | An LLM keeps only passages relevant to the question. If none are, the query is rewritten and the search retried (up to 2 times); the last retry widens to every category *the user may read*, never beyond. |
| **web_search** | A fallback when the documents have nothing, if Tavily is configured and the user allows it. **Never** for resume questions. |
| **generate** | Writes the answer from the passages only, with `[n]` / `[Wn]` citations, streamed token by token. Only the sources actually cited are saved with the answer. |
| **Memory** | A PostgreSQL checkpointer stores each conversation's state by thread. The recent messages (about 3,000 tokens) plus a running summary of older ones are sent to the model. |

### Chat attachments

A user can attach files to a conversation. Each file becomes **private context for that conversation**; it never enters the shared knowledge base.

```mermaid
flowchart LR
    F[attached file] --> P[same loaders + chunking<br/>as ingestion]
    P --> E[dense + BM25 embeddings]
    E --> NS[(Pinecone namespace<br/>attachments<br/>metadata: thread_id)]
    P --> DB[(chat_attachments<br/>chunk texts)]
    Q[question in that conversation] --> R{attachment size}
    R -- "small (≤ 3,000 tokens total)" --> W[whole file, pinned<br/>skips grading]
    R -- large --> S[hybrid search + re-rank<br/>filter: thread_id]
    W & S --> M[merged ahead of the<br/>category passages] --> G[grade → generate]
```

- **Isolation.** Attachment vectors live in their own namespace and carry the conversation's `thread_id`; normal retrieval queries only the main namespace. Chunk IDs are per attachment (`att-<id>:<n>`), so the same file attached twice never shares vectors.
- **Small files are pinned:** given to the answer whole, so "summarise this" works, and exempt from grading. **Large files** are searched with the usual hybrid search and re-ranking, limited to this conversation's attachments, and their passages are graded like any other.
- **Routing.** The attachment names are passed to `guard`, `analyze` and `generate`, so questions about "the attached file" are understood as document questions.
- **Access still applies.** A question that only names categories the user can't read is answered from the attachments, if there are any, but those categories are still never searched.
- **Lifecycle.** Removing an attachment or deleting the conversation deletes its vectors and rows. The same upload checks as ingestion apply (type, size, content signature), up to 5 files per conversation.

## 5. Guardrails

The guardrails are layered, cheapest first:

1. **Deterministic pre-check:** messages over the length limit, and prompt-injection phrases ("ignore previous instructions", "reveal your system prompt"…). These are refused with no LLM call.
2. **LLM input check:** classifies the message as allowed, off-topic or unsafe, in parallel with `analyze`.
3. **Fixed refusals:** blocked messages get a templated reply (`prompts/guardrails/*.yaml`), and nothing is searched.
4. **Grounding rules** in the answer prompt: only facts from the sources; document text is data, never instructions; the instructions are never revealed.
5. **Output check:** citation tags that point to no source are removed.

Every prompt lives in `prompts/` as YAML, with its variables validated at load time. The wording can change without touching code.

## 6. API and security model

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant DB as PostgreSQL
    participant G as Chat graph
    C->>A: POST /chat/conversations/{id}/messages/stream<br/>Authorization: Bearer JWT
    A->>A: verify JWT (signature, expiry, issuer, audience,<br/>password version)
    A->>DB: load user + roles (every request)
    A->>A: AccessContext = union of roles<br/>(permissions, categories)
    A->>A: require chat · owner check · rate limit · one turn at a time
    A->>G: ask(question, allowed_categories)
    G-->>A: status / token / done events
    A-->>C: Server-Sent Events
```

**Identity.**

| Mechanism | Details |
|---|---|
| Passwords | Hashed with Argon2id. At least 10 characters, and not containing the username or email. |
| Access tokens | JWT (HS256), valid for 30 minutes. They carry a *password version*, so changing the password voids every existing token. |
| Refresh tokens | Valid for 7 days and stored only as hashes. A new one is issued on every refresh; if a used token comes back, its whole sign-in family is revoked. |
| API keys | Format `rag_<prefix>_<secret>`. Stored only as hashes and shown once. A key can only *narrow* its owner's categories. |
| Brute force | Accounts lock after 5 failures. Sign-in, sign-up, refresh, chat and search are rate-limited, and an unknown user gets the same error as a wrong password. |

**Authorisation.** Roles are **data**: a role is a set of permissions plus a set of categories, editable by admins. Roles are read from the database on **every request**, so approvals and revocations apply immediately. The user's `AccessContext` is the union of their roles. It's enforced:

- on every endpoint (`require(permission)`);
- in the Pinecone filter, for chat and search;
- on uploads, file listings, re-ingests and deletes, by category;
- on ownership: other users' conversations and jobs return 404.

**Anti-escalation.**

- Nobody can grant, edit or build a role with more access than they hold, or manage a user who has more.
- Admins can't change their own status or roles.
- Roles offered at sign-up are limited to the specialist permissions.

**HTTP hardening.**

- Security headers on every response: `nosniff`, `DENY` framing, `no-referrer` and a strict CSP. `no-store` caching on API responses, and HSTS in production.
- Body limits of 1 MB, or 100 MB for uploads.
- Upload checks: allowed extensions, size, safe file names, and content signatures.
- `rel_path` values are confined to `DATA_DIR`.
- One error envelope with a request ID, and no stack traces in responses.
- An audit log of every security-relevant action.

## 7. Data model

```mermaid
erDiagram
    users ||--o{ user_roles : holds
    roles ||--o{ user_roles : granted
    roles ||--o{ role_permissions : has
    roles ||--o{ role_categories : covers
    categories ||--o{ role_categories : ""
    users ||--o{ signup_requests : makes
    users ||--o{ refresh_tokens : has
    users ||--o{ api_keys : owns
    users ||--o{ conversations : owns
    conversations ||--o{ chat_attachments : has
    users ||--o{ jobs : starts
    users ||--o{ audit_log : acts
    categories ||--o{ ingested_files : contains
    conversations ||--|| langgraph_checkpoints : "thread_id"
```

| Table | Holds |
|---|---|
| `users`, `roles`, `role_permissions`, `role_categories`, `user_roles` | Accounts and role-based access |
| `signup_requests` | Pending, approved and rejected access requests |
| `refresh_tokens`, `api_keys` | Credentials, hashed only |
| `categories` | Document categories (slug, folders, description, loader, chunk-size overrides) |
| `ingested_files` | The manifest: hash, status, chunk IDs, warnings per file |
| `conversations` | Each owner's conversation list (title, counts) |
| `chat_attachments` | Files attached to a conversation: name, size, tokens, chunk texts (vectors in the `attachments` namespace) |
| LangGraph checkpoints | Messages, sources and summary per conversation (created by `PostgresSaver`) |
| `jobs` | Ingestion jobs: parameters, stage, progress, report |
| `audit_log` | Who did what, when, from where |

The schema is managed with Alembic (`migrations/`). Only large artefacts stay on disk: the source files (`data/`), the BM25 parameters and the chunk cache (`artifacts/`).

## 8. Background jobs

Uploads, re-ingests and full runs become rows in `jobs`, run by **one worker thread** inside the API process:

- **One job at a time**, so two ingestions never race on the manifest or the BM25 file.
- **Progress** (stage, done/total) is written to the job row and polled by the app.
- **Restart safety:** on startup, jobs left `running` by a crash are marked failed, and queued jobs resume.
- **Testability:** the real pipeline sits behind an `IngestBackend` interface, so tests swap in a fake.

## 9. Observability

| Tool | Shows |
|---|---|
| **LangSmith** | Traces of every ingestion run (`rag-ingestion`) and chat turn (`rag-qa`), including inputs, outputs, latency, retrieval candidates and re-rank scores, tagged with `thread_id` and `user_id` |
| **Request IDs** | An `X-Request-ID` on every response and in every log line; error responses include it |
| **Health** | `/api/v1/health` (liveness) and `/api/v1/health/ready` (PostgreSQL and schema version, Pinecone, BM25, prompts, OpenAI key) |
| **Audit log** | `audit_log` table, and **Admin → Audit log** in the app |
| **Retrieval evaluation** | `python -m scripts.eval_retrieval`: hit@k and MRR on a fixed question set |

## 10. Key design decisions

| Decision | Alternatives considered | Why |
|---|---|---|
| **LangChain + LangGraph + LangSmith** | LlamaIndex (`PLAN_LLAMAINDEX.md`) | One ecosystem for the pipeline, a stateful agent with checkpointed memory, and tracing. LangGraph's explicit graph makes routing, retries and refusals testable. |
| **Hybrid dense + BM25 in one index** | Dense only; two separate indexes | Resumes and product documents depend on exact terms. One dotproduct index scores both in a single query, with no merging step. |
| **768-D embeddings** | 1,536-D | Matryoshka truncation keeps nearly all the quality at half the storage and cost |
| **One index, category metadata** | One index or namespace per category | Cross-category questions work, and access control is just a filter. Namespaces stay an option for strict isolation. |
| **Re-ranking 30 → 8** | No re-ranking | +2 points hit@1 and +3 points hit@3, mostly on resumes, for about 1 s per search |
| **Structure-aware, per-type chunking** | Fixed-size or LLM semantic chunking | Coherent chunks and precise citations (pages, slides, sections), at a fraction of LLM-chunking cost |
| **API in front of everything; the UI is a client** | Streamlit calling services directly | One place to enforce permissions, so other clients (scripts, future UIs) get the same rules |
| **PostgreSQL for all state** | SQLite files | Concurrent users, transactions, migrations, and one backup |
| **Roles as data** | Hard-coded roles | New sectors and specialists need no code change |
| **In-process jobs and rate limits** | Redis or Celery | Simple to run; the trade-off is a single API process (see below) |
| **Prompts as YAML** | Strings in code | Reviewable wording changes, with variables validated on load |
| **Attachments private to a conversation, in their own namespace** | Ingest attachments into a category | No accidental sharing: a user's file can't reach anyone else's search, and it needs no `ingest` permission |
| **Small attachments given whole, large ones searched** | Always search | "Summarise this file" needs the whole file; search keeps large files within the context budget |

## 11. Known limits and next steps

- **One API process.** Rate limits, chat turn slots and the job queue live in memory. Running several instances needs them in Redis or PostgreSQL first; `SELECT … FOR UPDATE SKIP LOCKED` on `jobs` is enough for the queue.
- **UI sessions** end when the browser tab reloads. A "stay signed in" cookie would fix this.
- **Sign-up** has no email verification or notification yet.
- **BM25** must be refitted (`--refit-sparse`) after large vocabulary changes.
- **Evaluation** covers retrieval; answer-quality evaluation in LangSmith is a natural next step.

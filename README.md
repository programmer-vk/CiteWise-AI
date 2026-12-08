# CiteWise

> **Ask your documents. Every answer cited.**
> A multi-sector document assistant with hybrid search, a LangGraph agent and role-based access.

**Ask questions in plain language across a company's documents (resumes, banking policies, product pages, course rules, airline decks, technical docs) and get answers that cite the exact file and page. Each person sees only the document categories their role allows.**

![Chat answer citing its sources](docs/images/05-chat-answer.png)

It is a complete retrieval-augmented generation (RAG) application:

- an ingestion pipeline that understands PDFs, Word, PowerPoint, HTML and Markdown;
- hybrid semantic and keyword search with re-ranking in Pinecone;
- a LangGraph chat agent with memory and guardrails;
- a secured FastAPI backend with sign-up, roles and an audit log;
- a Streamlit web app.

Everything runs locally or in Docker.

---

## Why we built it

Organisations keep knowledge in many formats and many places. A recruiter searching 2,500 resumes, a bank officer checking loan eligibility, and an engineer looking up an API detail all lose time to the same problems:

| Problem | How this project addresses it |
|---|---|
| **Keyword search misses meaning; semantic search misses exact terms** (product codes, skill names, policy numbers) | **Hybrid search**: dense OpenAI embeddings plus BM25 keywords in one Pinecone index, re-ranked by a cross-encoder |
| **Chatbots invent answers** | Answers are **grounded**: generated only from retrieved passages, with `[1]`-style citations to the file and page or slide. Citations that point to nothing are removed. |
| **One assistant for every team leaks information** (HR files visible to everyone) | **Role-based access**: every search is filtered to the categories the user's roles grant, enforced on the server |
| **Documents change** | **Incremental ingestion**: only new or changed files are re-embedded; old vectors are replaced or pruned |
| **"Why did it answer that?"** | **Traceability**: LangSmith traces every step, sources are saved with each answer, and admin actions go to an audit log |
| **Off-topic or manipulative prompts** | **Guardrails**: a prompt-injection pre-check, an LLM topic check, fixed refusals and grounding rules |

It was also built as a reference implementation: a realistic, end-to-end RAG system with production concerns (authentication, permissions, migrations, background jobs, tests, Docker) rather than a notebook demo.

## What you can do with it

- **Ask questions with citations.** "What loans does ZX Bank offer for farmers?" returns an answer with sources, the file, pages and a relevance score. Follow-up questions keep the context.
- **Attach your own file to a chat.** Ask "does the attached plan match our loan rules?", and the answer combines your file with the knowledge base, citing both. Attachments stay private to that conversation.
- **Find people and facts across thousands of documents.** "Find candidates with Python and machine learning experience" searches 2,484 resumes in seconds.
- **Add documents yourself.** Upload files, preview how they'll be chunked, and ingest them, with a progress bar. New categories can be created from the app.
- **Control who sees what.**
  - Users sign up and request a role, and an admin approves it.
  - Roles grant document categories and permissions.
  - Every change is audited.
- **Integrate it.** A documented REST API (OpenAPI/Swagger) with streaming answers (Server-Sent Events) and API keys for scripts.
- **Run it anywhere.** Locally on Windows, or with `docker compose --profile app up -d --build`.

## Who it is for

| Who | What they get |
|---|---|
| **Business users and specialists** (HR recruiters, bank staff, engineers, academic staff…) | A chat that answers from *their* documents only, with sources they can check |
| **Content owners** | Self-service upload, preview and re-ingestion for their own categories |
| **Administrators** | Sign-up approval, users and roles, new categories, full re-indexing, the audit log |
| **Developers and integrators** | A REST API, API keys, and streaming |
| **Engineers learning RAG** | A complete, tested codebase covering chunking strategies, hybrid search, re-ranking, LangGraph agents, auth and deployment |

The sample corpus covers six sectors: **2,720 files, about 11,700 chunks**. The companies (ZX Bank, Aventro Motors, Cendara University, CloudWay-24, Velvera Technologies) are fictional.

| Category | Source | Files |
|---|---|---:|
| `cv` | Resumes (PDF) | 2,484 |
| `banking` | ZX Bank (PDF) | 71 |
| `automotive` | Aventro Motors (HTML) | 50 |
| `education` | Cendara University (DOCX) | 40 |
| `aviation` | CloudWay-24 (PPTX) | 37 |
| `technical` | Velvera Technologies (Markdown) | 38 |

## A quick tour

| | |
|---|---|
| ![Sign in](docs/images/01-sign-in.png) **Sign in or sign up.** New users request a role. | ![Pending](docs/images/03-access-pending.png) **Approval first.** No documents until an admin approves. |
| ![Sources](docs/images/06-chat-sources.png) **Every answer cites its sources**: file, pages, relevance. | ![No access](docs/images/06b-chat-no-access.png) **Access is enforced.** A banking user can't search resumes. |
| ![Attachment answer](docs/images/18-chat-attachment-answer.png) **Attach a file to the chat.** The answer compares it with the bank's documents. | ![Attachment sources](docs/images/19-chat-attachment-sources.png) **Attached files are labelled** among the sources. |
| ![Preview](docs/images/07-ingestion-preview.png) **Upload and preview chunks** before anything is embedded. | ![Index status](docs/images/15-index-status-admin.png) **Index status** per category. |
| ![Sign-up requests](docs/images/11-admin-signup-requests.png) **Admins approve requests** and choose the roles. | ![API docs](docs/images/17-api-docs.png) **A REST API** with interactive docs. |

More screens and a walkthrough for each role are in the [User guide](docs/user-guide.md).

## How it works

```mermaid
flowchart LR
    subgraph Ingestion
        F[Files in data/<br/>PDF · DOCX · PPTX · HTML · MD] --> L[Loaders + OCR] --> C[Structure-aware chunking<br/>+ contextual headers]
        C --> E[Dense 768-D OpenAI<br/>+ sparse BM25]
    end
    E --> P[(Pinecone<br/>hybrid index)]
    U[Streamlit app] -->|HTTPS / JSON / SSE| A[FastAPI<br/>auth · roles · audit]
    A --> G[LangGraph chat agent<br/>guard → analyze → retrieve → rerank → grade → generate]
    G --> P
    G --> O[OpenAI gpt-4.1-mini]
    A --> D[(PostgreSQL<br/>users · roles · manifest · chats · jobs)]
```

1. **Ingestion.** Each file type gets its own loader and chunking strategy: one slide per chunk for decks, section chunks plus a summary chunk for resumes, header-aware splits for documents. Chunks get a short context header and are embedded twice, densely (OpenAI `text-embedding-3-small`, 768 dimensions) and sparsely (BM25).
2. **Asking.** The LangGraph agent:
   - checks the message (guardrails) while it rewrites the question and picks categories;
   - runs a hybrid search limited to the user's categories, and re-ranks 30 candidates down to 8;
   - grades the passages, retrying with a rewritten query if needed;
   - then writes a cited answer, streamed token by token.
3. **Access.** FastAPI authenticates every request (a JWT or an API key), loads the user's roles from PostgreSQL and enforces permissions and categories on every endpoint and in the search filter itself.

The full design, with the reasons behind each choice, is in [Architecture](docs/architecture.md).

## Tech stack

| Area | Technology |
|---|---|
| LLM framework | LangChain, **LangGraph** (agent and memory), **LangSmith** (tracing) |
| Models | OpenAI `gpt-4.1-mini` (answers, routing), `text-embedding-3-small` @ 768-D |
| Vector search | **Pinecone** serverless, dotproduct hybrid index, hosted `bge-reranker-v2-m3` re-ranker |
| Keyword search | BM25 (`pinecone-text`) |
| Parsing | PyMuPDF and its layout model, Tesseract OCR, python-docx/mammoth, python-pptx, BeautifulSoup |
| Backend | **FastAPI**, SQLAlchemy 2 (async), Alembic, **PostgreSQL 18**, Argon2id, JWT |
| Frontend | **Streamlit** (a client of the API) |
| Web search (optional) | Tavily |
| Delivery | Docker, Docker Compose, GitHub Actions (CI/CD), Google Cloud Run, Cloud SQL, Artifact Registry |
| Quality | pytest: 224 tests, including PostgreSQL integration and UI tests |

## Quick start

Prerequisites: Python 3.12, Docker Desktop, and OpenAI and Pinecone API keys (LangSmith and Tavily are optional).

```powershell
git clone <your-repo-url> citewise; cd citewise
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env                    # fill in the keys, POSTGRES_PASSWORD and JWT_SECRET_KEY

docker compose up -d db                   # PostgreSQL
python -m alembic upgrade head            # tables
python -m scripts.setup_checkpointer      # chat history tables
python -m scripts.seed_categories; python -m scripts.seed_roles
python -m scripts.create_admin --username admin --email you@example.com
python -m scripts.ingest --all            # documents -> Pinecone (about $0.07 for the sample corpus)

python -m scripts.run_api                 # terminal 1: API on http://localhost:8010/docs
streamlit run app/streamlit_app.py        # terminal 2: app on http://localhost:8501
```

Or run everything in containers: `docker compose --profile app up -d --build`.

To host it, every push to `master` is tested and deployed to Google Cloud Run by GitHub Actions. See [Deployment](docs/deployment.md).

The step-by-step version, with checks after each step, is in [Getting started](docs/getting-started.md).

## Documentation

| Guide | For | Contents |
|---|---|---|
| [Getting started](docs/getting-started.md) | Everyone setting it up | From a clean machine to your first answer, step by step; Docker alternative |
| [User guide](docs/user-guide.md) | Users and admins | Every screen, by role: signing up, chatting, uploading, approving, roles |
| [Architecture](docs/architecture.md) | Engineers | Ingestion, chunking, hybrid search, the chat agent, guardrails, the security model, data model, design decisions |
| [API reference](docs/api.md) | Integrators | Endpoints, authentication, streaming, errors, PowerShell and curl examples |
| [Operations](docs/operations.md) | Whoever runs it | Commands, Docker, the production checklist, database access, troubleshooting |
| [Deployment](docs/deployment.md) | Whoever hosts it | GitHub Actions CI/CD, deploying to Google Cloud Run with Cloud SQL, Secret Manager and Cloud Storage |
| [Development](docs/development.md) | Contributors | Project layout, tests, prompts, migrations, extending, publishing to GitHub |

Design history: [PLAN.md](PLAN.md) (ingestion and chat), [PLAN_API.md](PLAN_API.md) (API, auth, PostgreSQL), [PLAN_LLAMAINDEX.md](PLAN_LLAMAINDEX.md) (the LlamaIndex alternative we considered).

## Project status

All planned phases are complete:

1. ingestion;
2. hybrid search and re-ranking;
3. the chat agent with memory, guardrails and web fallback;
4. PostgreSQL;
5. the FastAPI backend with authentication and roles;
6. the ingestion API with jobs;
7. the Streamlit client;
8. hardening and Docker;
9. CI/CD with GitHub Actions, and deployment to Google Cloud Run.

Possible next steps are listed at the end of [PLAN_API.md](PLAN_API.md).

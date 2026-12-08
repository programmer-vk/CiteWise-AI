# Development

For contributors: how the code is organised, how to test it, how to extend it, and how to publish it.

**Contents:** [Project layout](#project-layout) · [Conventions](#conventions) · [Tests](#tests) · [Extending](#extending-the-system) · [Prompts](#prompts) · [Retrieval evaluation](#retrieval-evaluation) · [Publishing to GitHub](#publishing-to-github)

---

## Project layout

```
citewise/
├── app/                     Streamlit app, a client of the API only
│   ├── api_client.py        httpx client: token refresh, SSE parsing, ApiError (no Streamlit imports)
│   ├── shared.py            per-session client, current user, error display, source rendering
│   ├── streamlit_app.py     pages chosen by the user's status and permissions
│   └── views/               login, signup, pending, chat, ingestion, admin, account
├── config/
│   ├── settings.py          every setting, read from .env and validated
│   └── categories.yaml      file rules + the seed categories
├── src/
│   ├── api/                 FastAPI: main (app factory), routers/, services/, schemas/, deps, errors,
│   │                        middleware (request ids, security headers, body limits), rate limits
│   ├── auth/                passwords (Argon2id), tokens and API keys, AccessContext, seeded roles
│   ├── chat/                LangGraph: state, nodes, graph, service, guardrails; memory/; tools/web_search
│   ├── common/              logging, LangSmith tracing, prompt loader, utilities
│   ├── db/                  SQLAlchemy engine + models
│   ├── ingestion/           discovery, loaders/, chunking/, embeddings/, vectorstore/, manifest, pipeline
│   └── retrieval/           hybrid searcher, re-ranker
├── prompts/                 every LLM prompt as YAML (chat/, guardrails/, memory/)
├── migrations/              Alembic history
├── scripts/                 CLI: run_api, ingest, search, chat, create_admin, seed_*, check_setup, eval_retrieval…
├── tests/                   unit tests; tests/api/ for API and PostgreSQL integration tests
├── eval/                    retrieval evaluation questions
├── data/                    source documents, one folder per category
├── artifacts/               generated: BM25 parameters, chunk cache (gitignored)
├── docs/                    this documentation; docs/images/ screenshots
├── .github/                 CI (tests + image) and deploy workflows, Dependabot
├── deploy/gcp/              Google Cloud: bootstrap, data sync, deploy script, production settings
├── Dockerfile, docker-compose.yml, docker/
└── PLAN.md, PLAN_API.md, PLAN_LLAMAINDEX.md   design history and decisions
```

Dependencies point inward:

```
app → (HTTP) → api → auth, chat, retrieval, ingestion → db, common, config
```

The API is the only layer that knows about HTTP. `src/auth/` doesn't import FastAPI, and `app/` doesn't import `src/`.

## Conventions

- **Settings** come only from `config/settings.py`. Don't read environment variables elsewhere.
- **Prompts** live only in `prompts/*.yaml`. Code fills in variables and never contains prompt wording.
- **API endpoints** use `Annotated` dependencies (`DB`, `ActiveAccess`, `require(Permission.X)`), Pydantic schemas in `src/api/schemas/`, and raise `AppError` subclasses. Errors always use the `{"error": {...}}` envelope.
- **Business rules** go in `src/api/services/` or the domain packages, not in routers.
- **Sync services** (LangGraph, Pinecone, OpenAI) are called with `run_in_threadpool` from async endpoints.
- **Every security-relevant action** is written with `audit(...)`.
- **Database changes** go through Alembic migrations, never manual SQL.

## Tests

```powershell
docker compose up -d db                 # the PostgreSQL tests use the rag_system_test database
pytest                                  # all 224 tests (about 1-2 minutes)
pytest -m "not postgres"                # only the tests that need no database
pytest -m postgres                      # only the PostgreSQL integration tests
pytest tests/api/test_chat_api.py -q    # one area
```

| Area | Files | Approach |
|---|---|---|
| Chunking, loaders, prompts, guardrails, rerank, config | `tests/test_*.py` | Pure unit tests |
| Chat graph and service | `tests/test_chat.py` | Fake LLM and fake searcher; checks routing, retries, refusals and the access scope |
| Chat attachments | `tests/test_attachments.py` | Fake parser, embedder and index; per-attachment ids, whole vs searched files, cleanup, use in the graph |
| Auth, sign-up, roles, API keys | `tests/api/test_auth.py` | Real app + PostgreSQL |
| Chat API, SSE, ownership | `tests/api/test_chat_api.py` | Real app + PostgreSQL + fake models |
| Search, categories, stats, admin | `tests/api/test_catalog_admin.py` | Recording searcher, fake Pinecone stats |
| Ingestion API and jobs | `tests/api/test_ingest_api.py`, `tests/test_ingest_unit.py` | Fake pipeline, real worker thread |
| Hardening | `tests/api/test_app.py` | Headers, body limits, production checks, OpenAPI |
| App | `tests/api/test_api_client.py`, `tests/test_streamlit_app.py` | Client against the real app (`TestClient`); Streamlit `AppTest` with a fake client |

**Test design:**

- No test calls OpenAI, Pinecone or Tavily. External services sit behind injectable dependencies (`get_chat_service`, `get_searcher`, `get_ingest_backend`, `get_job_worker`), which the tests override.
- PostgreSQL tests run against `TEST_DATABASE_URL`. Alembic migrates it once per session, and the project tables are truncated before each test. They're skipped if the database is unreachable.
- On Windows, async tests use a selector event loop, which psycopg's async mode requires.

## Extending the system

### A new document category

No code is needed. Create it in the app or with `POST /api/v1/categories`, then create a role for it. See [User guide → Adding a new category](user-guide.md#adding-a-new-category-and-its-specialists). Write the description carefully: the chat router uses it to pick categories.

### A new file type

1. Add a loader in `src/ingestion/loaders/` that returns Markdown-like text with structural metadata, and register it in `loaders/registry.py` (`BY_EXTENSION`, `BY_NAME`).
2. Add the extension to `supported_extensions` in `config/categories.yaml`.
3. For uploads, add a content signature to `SIGNATURES` in `src/api/services/ingest.py`.
4. Check chunk quality with `python -m scripts.inspect_chunks <file>` before ingesting.

### A new chunking strategy

Add it under `src/ingestion/chunking/` and route to it in the chunking router. Bump `CHUNKER_VERSION` in `src/ingestion/prepare.py`, so cached chunks are rebuilt.

### A new API endpoint

1. Add a router (or a function in an existing router) using the shared dependencies.
2. Add schemas in `src/api/schemas/` and logic in `src/api/services/`.
3. Add the matching method to `app/api_client.py` if the app needs it.
4. Add tests in `tests/api/`.

### A new permission

1. Add it to `src/auth/permissions.py`.
2. Use it with `require(Permission.NEW)`.
3. Grant it to roles in the app; the `admin` role holds all permissions.

### A new graph step

Add a method to `ChatNodes` (`src/chat/nodes.py`), wire it in `src/chat/graph.py`, add a progress message in `describe_step` (`src/chat/service.py`), and test it with the fakes in `tests/test_chat.py`.

## Prompts

Each prompt is a YAML file in `prompts/` with `name`, `version`, `description`, `used_by`, `input_variables` and the template. See [prompts/README.md](../prompts/README.md). The loader checks that the declared variables match the template. `pytest tests/test_prompts.py` renders every prompt.

To change how the assistant answers, edit `prompts/chat/answer.yaml`. To change the refusals, edit `prompts/guardrails/*.yaml`.

## Retrieval evaluation

`eval/retrieval_questions.yaml` holds questions with their expected source files. `python -m scripts.eval_retrieval` reports hit@1, hit@3, hit@8 and MRR for hybrid order against re-ranked order. Add a question whenever a real query retrieves the wrong document, then tune `HYBRID_ALPHA`, chunking or prompts against it.

## Publishing to GitHub

The project isn't a git repository yet. Before the first push, check what would be published.

**1. Create the repository and check that no secrets are included:**

```powershell
cd <project folder>
git init -b master
git check-ignore -v .env              # must print a .gitignore rule; if it prints nothing, STOP
git add .
git status --short | Select-String "\.env$|\.venv|artifacts/"   # must print nothing
```

`.gitignore` already excludes `.env`, `.venv/`, `artifacts/` (BM25, the chunk cache, old SQLite files) and caches. `.env.example` is meant to be committed; it holds no real values.

**2. Decide about `data/` (69 MB).**

- The resumes in `data/resumes/` are real-world CVs and can contain names and personal details. **Don't publish them in a public repository** unless you are sure their licence and privacy allow it.
- To leave them out, add `data/resumes/` to `.gitignore` before `git add .`, and say in the README where to get them.
- The other folders hold fictional companies and are small.

**3. Commit and push:**

```powershell
git commit -m "CiteWise: ingestion, hybrid search, LangGraph chat, FastAPI with roles, Streamlit, Docker"
# Create an empty repository on github.com (no README), then:
git remote add origin https://github.com/<you>/citewise.git
git push -u origin master
```

With the GitHub CLI, `gh repo create citewise --private --source . --push` does the last two steps. Start **private**, review the repository on GitHub, then make it public if you want to.

**4. After publishing:**

- **Add a licence** (`LICENSE`); without one, others may not legally reuse the code. MIT or Apache-2.0 are common choices.
- **Rotate any key that was ever committed by mistake.** Removing it from the history isn't enough once it has been pushed.
- **Continuous integration is already set up.** [.github/workflows/ci.yml](../.github/workflows/ci.yml) runs the tests with PostgreSQL and builds the image on every push and pull request. To deploy to Google Cloud as well, see [Deployment](deployment.md).

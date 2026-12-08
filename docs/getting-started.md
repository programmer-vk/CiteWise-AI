# Getting started

This guide takes you from a clean Windows machine to a working system: documents indexed, an administrator account, and your first cited answer. Each step ends with a check, so you know it worked before moving on.

The commands are for **PowerShell on Windows**. On macOS or Linux, use `source .venv/bin/activate` and `cp` instead of `copy`; everything else is the same. To skip the Python setup entirely, see [Run everything in Docker](#alternative-run-everything-in-docker).

**Contents:** [1. Prerequisites](#1-prerequisites) · [2. Get the code](#2-get-the-code-and-install) · [3. Configure](#3-configure) · [4. Database](#4-start-the-database) · [5. Admin](#5-create-your-administrator) · [6. Index documents](#6-index-the-documents) · [7. Start](#7-start-the-api-and-the-app) · [8. First answer](#8-ask-your-first-question) · [9. Onboard a user](#9-onboard-a-colleague) · [Daily use](#daily-use) · [Docker](#alternative-run-everything-in-docker)

---

## 1. Prerequisites

| You need | What for | Where to get it |
|---|---|---|
| **Python 3.12** | Runs the project | python.org (tick "Add python.exe to PATH") |
| **Docker Desktop** | Runs PostgreSQL. You can use your own PostgreSQL server instead; see [Operations](operations.md#using-your-own-postgresql-server). | docker.com |
| **OpenAI API key** | Embeddings and answers | platform.openai.com |
| **Pinecone API key** | The vector index (the free tier is enough) | app.pinecone.io |
| LangSmith API key (optional) | Tracing every ingestion and chat step | smith.langchain.com |
| Tavily API key (optional) | Web-search fallback in chat | tavily.com |
| Tesseract (optional) | OCR for scanned PDFs | [UB-Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki) |

**Costs.** Embedding the sample corpus once costs about **$0.07**, about 3.5 million tokens. A chat question costs a fraction of a cent with `gpt-4.1-mini`. Pinecone's free tier holds the index.

## 2. Get the code and install

```powershell
git clone <your-repo-url> citewise
cd citewise
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # the prompt now starts with (.venv)
pip install -r requirements.txt
```

> **Every command in this guide runs from the project folder (`citewise`), with `(.venv)` active.** If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.\.venv\Scripts\python.exe` instead of `python`.

**Check:** `python -c "import fastapi, langgraph, pinecone; print('ok')"` prints `ok`.

## 3. Configure

```powershell
copy .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(64))"     # copy the output
```

Open `.env` and fill in:

| Setting | Value |
|---|---|
| `OPENAI_API_KEY`, `PINECONE_API_KEY` | Your keys |
| `LANGSMITH_API_KEY` | Optional; set `LANGSMITH_TRACING=false` if you have none |
| `TAVILY_API_KEY` | Optional; leave empty to disable web search |
| `POSTGRES_PASSWORD` | A long random password using **letters, digits, `-` and `_` only** |
| `DATABASE_URL`, `TEST_DATABASE_URL` | Replace `change-me-to-a-long-random-string` with the same password |
| `JWT_SECRET_KEY` | The value you just generated |
| `TESSERACT_CMD` | The path to `tesseract.exe`, or empty if it's on your PATH |

Everything else has sensible defaults; [Operations](operations.md#configuration-reference) explains each setting. `.env` holds secrets and is ignored by git. Never commit it.

## 4. Start the database

```powershell
docker compose up -d db                  # PostgreSQL 18 on localhost:5433 (+ a rag_system_test database)
python -m alembic upgrade head           # create the tables
python -m scripts.setup_checkpointer     # chat history tables (LangGraph checkpoints)
python -m scripts.seed_categories        # the six categories from config/categories.yaml
python -m scripts.seed_roles             # admin + one specialist role per category
```

**Check:** `python -m alembic current` ends with `(head)`, and `seed_roles` lists the roles it created.

Port 5433 is PostgreSQL's own port, not a web page. To browse the tables, see [Operations → Database access](operations.md#database-access).

## 5. Create your administrator

```powershell
python -m scripts.create_admin --username admin --email you@example.com
```

It asks for a password: at least 10 characters, and not containing the username or email.

**Check:** the script prints `'admin' is now an administrator.`

## 6. Index the documents

The sample documents are in `data/`, one folder per category. Preview first, then embed:

```powershell
python -m scripts.ingest --dry-run       # loads and chunks everything, makes no API calls, prints counts and cost
python -m scripts.ingest --all           # embeds and uploads to Pinecone (creates the index on the first run)
```

The first run parses 2,720 files and fits the BM25 keyword model on the whole corpus. Allow 10–30 minutes: the bank PDFs use a layout model at about 2 s per page. Parsed chunks are cached, so later runs skip unchanged files in seconds.

**Check:**

```powershell
python -m scripts.check_setup --online   # API keys, Pinecone index, BM25 file, database: all OK
python -m scripts.search "How many seats does the A350 have?" --category aviation
```

The search prints passages from `CloudWay-24/Airbus A350.pptx`.

## 7. Start the API and the app

Open **two terminals** (activate `.venv` in each):

| Terminal | Command | Then open |
|---|---|---|
| 1: API | `python -m scripts.run_api` | http://localhost:8010/docs |
| 2: App | `streamlit run app/streamlit_app.py` | http://localhost:8501 |

**Check:** http://localhost:8010/api/v1/health/ready reports `"status": "ready"` with every check `true`. The app shows the sign-in page.

![Sign-in page](images/01-sign-in.png)

## 8. Ask your first question

1. Sign in as `admin`.
2. On **Chat**, type *What loans does ZX Bank offer for farmers?*

The answer streams in with citations such as `[1]`. Open **Sources** to see the exact file, pages and relevance score.

![A cited answer](images/05-chat-answer.png)

Try a follow-up, *and what are the eligibility rules?*: the context carries over. Then try a resume question, *Find candidates with Python experience*.

## 9. Onboard a colleague

This is the normal path for everyone except the first admin:

1. **They sign up** at http://localhost:8501 → **Sign up**, choosing a role, for example *Banking specialist*.

   ![Sign-up form](images/02-sign-up.png)

2. **They can sign in, but see an "Access pending" page** until you approve them.
3. **You approve:** **Admin → Sign-up requests → Approve**. You can change the roles first.

   ![Approving a request](images/11-admin-signup-requests.png)

4. **They sign in again** and now see **Chat** and **Ingestion**, limited to their categories. A banking specialist asking about resumes gets a polite "no access" reply, and nothing is searched.

To add a sector of your own, such as mechanical manuals, see [User guide → Adding a new category](user-guide.md#adding-a-new-category-and-its-specialists).

**You're done.** The [User guide](user-guide.md) covers every screen. [Operations](operations.md) covers running it day to day and in production.

---

## Daily use

```powershell
docker compose up -d db                  # once per boot (Docker Desktop must be running)
python -m scripts.run_api                # terminal 1
streamlit run app/streamlit_app.py       # terminal 2
```

To stop: press Ctrl+C in both terminals, then `docker compose stop db`. Data is kept in the Docker volume. `docker compose down -v` **deletes** the database.

New documents can be added with the app (**Ingestion → Upload**) or by copying files into `data/<folder>/` and running `python -m scripts.ingest --all`; only new or changed files are processed.

## Alternative: run everything in Docker

You don't need Python on the host for this, only Docker and a filled-in `.env` (steps 3 and 5 still apply):

```powershell
docker compose --profile app up -d --build        # database, migrations + seeds, API, app
docker compose exec api python -m scripts.create_admin --username admin --email you@example.com
docker compose exec api python -m scripts.ingest --all
```

Open http://localhost:8501 (app) and http://localhost:8010/docs (API). `data/` and `artifacts/` are shared with the containers. Details are in [Operations → Docker](operations.md#running-in-docker).

## If something goes wrong

The most common problems (the virtual environment isn't active, the wrong folder, the database isn't running, a port in use) are in the [Troubleshooting table](operations.md#troubleshooting).

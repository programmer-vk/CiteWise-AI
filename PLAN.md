# Multi-Sector RAG System — Plan

Stack: LangChain · LangSmith · OpenAI API · Pinecone · Streamlit

The project has two parts:

- **Part 1: Data ingestion.** This plan covers it in detail.
- **Part 2: Retrieval and chat.** It is only sketched here and will be planned once Part 1 is done.

---

## 0. What is in `data/` today

| Folder               | File type | Count | Proposed category slug |
|----------------------|-----------|------:|------------------------|
| resumes              | .pdf      | 2,484 | `cv`                   |
| ZX Bank              | .pdf      |    71 | `banking`              |
| Aventro Motors       | .html     |    50 | `automotive`           |
| Cendara University   | .docx     |    40 | `education`            |
| CloudWay-24          | .pptx     |    37 | `aviation`             |
| Velvera Technologies | .md       |    38 | `technical`            |

The folder names are company names, not sectors. A config file, `config/categories.yaml`, will map each folder to a category, so a new folder only needs one new line there. Files such as `.DS_Store` are skipped.

---

## 1. Folder structure

```
rag-system/
├── .env.example                  # OPENAI_API_KEY, PINECONE_API_KEY, LANGSMITH_* vars
├── requirements.txt
├── README.md
├── PLAN.md
│
├── config/
│   ├── settings.py               # pydantic-settings: model names, dims, chunk sizes, index name
│   └── categories.yaml           # folder name -> category slug (+ optional chunking overrides)
│
├── data/                         # source documents (existing; path is configurable)
│
├── src/
│   ├── common/
│   │   ├── logger.py             # named logger.py so it doesn't shadow the stdlib logging module
│   │   ├── tracing.py            # LangSmith setup + @traceable helpers
│   │   └── utils.py              # file hashing, token counting (tiktoken), batching, retry
│   │
│   ├── ingestion/
│   │   ├── discovery.py          # walk data/, resolve category, compute file hash
│   │   ├── manifest.py           # SQLite record of ingested files (hash, chunk ids, status)
│   │   │
│   │   ├── loaders/              # file -> list[Document] with structural metadata
│   │   │   ├── base.py           # BaseLoader interface
│   │   │   ├── registry.py       # extension (+category) -> loader
│   │   │   ├── pdf_loader.py     # PyMuPDF4LLM -> markdown, page numbers, tables
│   │   │   ├── resume_loader.py  # PDF resume -> sections (Summary/Experience/Skills/...)
│   │   │   ├── html_loader.py    # BeautifulSoup clean (drop nav/footer/script) -> markdown
│   │   │   ├── docx_loader.py    # mammoth/python-docx, heading styles -> markdown
│   │   │   ├── pptx_loader.py    # python-pptx: slide title, body, tables, speaker notes
│   │   │   └── markdown_loader.py
│   │   │
│   │   ├── cleaning.py           # whitespace and unicode normalisation, header/footer removal
│   │   │
│   │   ├── chunking/
│   │   │   ├── base.py
│   │   │   ├── router.py             # picks a strategy by file type and category
│   │   │   ├── structure_aware.py    # markdown header split, then token-based recursive split
│   │   │   ├── slide_chunker.py      # one slide per chunk, merges small neighbours
│   │   │   ├── resume_chunker.py     # whole-CV summary chunk plus section chunks
│   │   │   ├── table_handler.py      # keeps tables whole, repeats the header row
│   │   │   └── contextual_header.py  # adds "Doc title > Section" before the chunk text
│   │   │
│   │   ├── metadata.py           # builds and validates the metadata schema (section 6)
│   │   │
│   │   ├── embeddings/
│   │   │   ├── dense.py          # OpenAI text-embedding-3-small with dimensions=768
│   │   │   └── sparse.py         # BM25 encoder: fit, save, load, encode
│   │   │
│   │   ├── vectorstore/
│   │   │   ├── index_manager.py  # create, describe and delete the Pinecone index
│   │   │   └── upserter.py       # batched hybrid upserts, delete by file
│   │   │
│   │   └── pipeline.py           # discover -> load -> clean -> chunk -> embed -> upsert
│   │
│   ├── retrieval/                # PART 2
│   │   ├── hybrid_retriever.py
│   │   └── reranker.py
│   │
│   └── chat/                     # PART 2: LangGraph agent + memory
│       ├── state.py              # ChatState: messages (add_messages), summary, sources, category
│       ├── nodes.py              # contextualize, route, retrieve, grade, rewrite, generate, summarize
│       ├── graph.py              # builds and compiles the graph with the checkpointer
│       ├── tools/
│       │   └── web_search.py     # Tavily web search fallback (blocked for cv, toggle in UI)
│       └── memory/
│           ├── checkpointer.py   # SqliteSaver now (PostgresSaver later): messages per thread
│           ├── conversations.py  # conversation list: thread_id, title, created/updated, delete
│           └── context.py        # trims and summarises old messages to fit the context window
│
├── scripts/
│   ├── create_index.py           # one-time index creation
│   ├── fit_sparse.py             # fits BM25 on the corpus, writes artifacts/bm25_params.json
│   ├── ingest.py                 # CLI: --category, --path, --dry-run, --force
│   └── inspect_chunks.py         # prints or exports chunks for a file to check quality
│
├── app/                          # Streamlit
│   ├── streamlit_app.py          # home page: index stats, counts per category
│   └── pages/
│       ├── 1_Upload_and_Ingest.py
│       ├── 2_Chunk_Preview.py
│       ├── 3_Manage_Index.py     # list ingested files, delete or re-ingest a file
│       └── 4_Chat.py             # PART 2: chat + sidebar with conversation history
│
├── artifacts/                    # gitignored
│   ├── bm25_params.json
│   ├── manifest.db
│   └── chat.db                   # PART 2: LangGraph checkpoints + conversation list
│
└── tests/
    ├── test_loaders.py
    ├── test_chunking.py
    └── test_pipeline_dry_run.py
```

---

## 2. Ingestion by category

1. **Discovery.** `discovery.py` walks `data/<folder>/**` and looks up the category for each folder in `categories.yaml`.
2. **SHA-256 hash.** Each file is hashed. If `manifest.db` already holds the same hash, the file is skipped. This makes re-runs idempotent and cheap.
3. **Changed files.** If a file's hash has changed, its old chunks are deleted (by `file_id`) before the new ones are upserted.
4. **CLI.**

   ```
   python scripts/ingest.py --category cv
   python scripts/ingest.py --all
   python scripts/ingest.py --path data/ZX\ Bank --dry-run
   ```

5. **Parallel work.** Loading uses a thread or process pool. The 2,484 resumes are the bulk of the work.

---

## 3. Chunking strategy (researched approach)

These principles apply to every file type:

- **Structure-aware first, size-based second.** Each file is first converted to markdown that keeps its headings. It is split on headings (`MarkdownHeaderTextSplitter`). Only sections that are still too long are split further with `RecursiveCharacterTextSplitter.from_tiktoken_encoder`. This keeps chunks semantically coherent and costs far less than LLM-based semantic chunking.
- **Sizes are measured in tokens, not characters.** The default target is about 500 tokens per chunk with 10–15% overlap (about 60 tokens). The minimum is about 50 tokens; smaller chunks are merged into their neighbour.
- **Contextual chunk headers.** Before embedding, each chunk gets a short prefix: `[Category] Document title > H1 > H2`. This cheap form of contextual retrieval noticeably improves recall for chunks that lose meaning on their own. The full LLM-generated context described by Anthropic is an optional flag, off by default for cost.
- **Tables are never split mid-row.** A table that is too large is split by rows, and the header row is repeated in each part.
- **Exact duplicates are dropped.** Chunks with the same text hash (for example repeated disclaimers and footers) are removed.

| Type / category | Loader | Chunking |
|---|---|---|
| **PDF (banking)** | `pymupdf4llm` turns each page into markdown, keeping headings and tables. Running headers and footers are stripped. Scanned pages fall back to OCR. | Structure-aware split at about 500 tokens. Metadata records the page range. |
| **PDF (cv)** | Text extraction, then a regex and heading detector finds the sections: Summary, Experience, Education, Skills, Projects, Certifications. | **Parent-child.** Chunk 1 is a compact whole-resume summary (name, role, years of experience, skills). It answers "find candidates with X". The other chunks are one per section, each with the candidate name added, and answer detailed questions. Fields such as skills and years of experience also go into metadata for filtering. |
| **HTML (automotive)** | BeautifulSoup removes script, style, nav, header and footer, then markdownify converts the rest. | `HTMLHeaderTextSplitter`-style split on h1–h3, then recursive split at about 500 tokens. |
| **DOCX (education)** | `mammoth` turns Heading 1–3 styles into markdown headings. Tables are kept. | Structure-aware split at about 500 tokens. |
| **PPTX (technical)** | `python-pptx` reads each slide's title, bullet hierarchy, tables and speaker notes. | **One slide per chunk.** Neighbouring slides under about 80 tokens are merged. The deck title and slide number go in the header. |
| **MD (technical)** | Read directly. Front-matter becomes metadata. | `MarkdownHeaderTextSplitter` on #, ## and ###, then recursive split at about 500 tokens. Code blocks are kept whole. |

`scripts/inspect_chunks.py` lets you check chunk quality on a sample of each type before anything is embedded.

---

## 4. Embeddings: dense (768D) plus sparse for hybrid search

**Dense model.** OpenAI `text-embedding-3-small` with `dimensions=768`. The text-embedding-3 models support native dimension reduction (Matryoshka representation learning), so 768D keeps nearly all of the model's quality at about half the storage. It is called through `langchain_openai.OpenAIEmbeddings(model=..., dimensions=768)` in batches of 100, with retry and backoff.

> **Decided:** 768 dimensions.

**Sparse encoder.** `BM25Encoder` from `pinecone-text`, fitted on the whole corpus with `scripts/fit_sparse.py` and saved to `artifacts/bm25_params.json`. It catches exact terms that dense vectors miss: names, product codes, account and policy numbers, and skill keywords in CVs. Files uploaded later through the UI are encoded with the same fitted parameters. Re-fit and re-upsert periodically if the vocabulary drifts.

The alternative is Pinecone's hosted `pinecone-sparse-english-v0` model, which needs no fitting. It can be switched in through config.

**At query time (Part 2),** scores are combined as `alpha*dense + (1-alpha)*sparse`. Alpha is tunable; start at about 0.7.

---

## 5. Pinecone index

- **Settings.** Serverless (AWS us-east-1), `dimension=768`, and `metric="dotproduct"`. Dotproduct is **required** for sparse-dense hybrid vectors in a single index.
- **Namespaces.** Everything goes into one `default` namespace, and categories are separated with a `category` metadata filter. This lets one query cover several categories. Namespaces per category are an option if strict isolation is ever needed.
- **Vector ID.** `{category}:{file_id}:{chunk_idx}`. It is deterministic, so a re-upsert overwrites rather than duplicates.
- **Upsert.** Batches of 100 `{id, values, sparse_values, metadata}`, with retry.
- **Deleting a file.** Delete by the IDs stored in the manifest. Serverless indexes do not support delete-by-metadata, which is why the manifest keeps the chunk IDs.

---

## 6. Metadata schema (per chunk)

| Field | Example | Use |
|---|---|---|
| `text` | chunk content (without the context header) | returned to the LLM |
| `category` | `banking` | filter |
| `source_folder` | `ZX Bank` | display |
| `source_file` | `loan_policy_2024.pdf` | citation |
| `file_type` | `pdf` | filter |
| `file_id` | sha256[:16] | delete and update |
| `doc_title` | from the document or the filename | context |
| `section_path` | `Lending > Eligibility` | context and citation |
| `page_start` / `page_end` | 4 / 5 | PDF citation |
| `slide_number` | 12 | PPTX citation |
| `chunk_index` / `total_chunks` | 3 / 18 | neighbour expansion |
| `chunk_type` | `text` / `table` / `slide` / `cv_summary` / `cv_section` | filter |
| `token_count` | 487 | diagnostics |
| `ingested_at` | ISO timestamp | freshness |
| CV only: `resume_id`, `job_category`, `job_title`, `skills` (list) | | candidate filtering (the resumes are anonymised, so there is no candidate name; years of experience were dropped because the date formats vary too much to compute reliably) |

Each vector's metadata stays well under Pinecone's 40 KB limit. Fields are never null; empty ones are left out.

---

## 7. Streamlit UI (ingestion side)

The UI calls the same `pipeline.py` as the CLI, so there is no duplicated logic.

- **Upload & Ingest.** Upload files of several types, pick an existing category or create a new one, then run the pipeline with a progress bar per stage. It ends with a summary: chunks created, tokens and estimated cost. Uploaded files are saved to `data/<category>/` so the folder stays the source of truth.
- **Chunk Preview.** A dry run on an uploaded file: it shows the chunks, their token counts and metadata before anything is upserted.
- **Manage Index.** Index stats (vector count per category, read from the manifest), the list of ingested files, and buttons to re-ingest or delete a file.
- **Home.** API key and connection status, the index description, and a link to the LangSmith project.

---

## 8. LangSmith observability

- Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT=rag-ingestion` in `.env`.
- Each pipeline stage is wrapped with `@traceable` (load, chunk, embed, upsert). Inputs and outputs are kept small: counts and file names, not full text.
- Each ingestion run is tagged with its category and run ID, so you can see failures and latency per file.
- In Part 2, retrieval and generation traces plus evaluation datasets will go in a separate project, `rag-qa`.

---

## 9. Key dependencies

```
langchain, langchain-openai, langchain-pinecone, langchain-text-splitters, langsmith
openai, pinecone, pinecone-text
pymupdf, pymupdf4llm, (optional) pytesseract for OCR
beautifulsoup4, markdownify, mammoth, python-docx, python-pptx
tiktoken, pydantic-settings, pyyaml, tenacity, tqdm
streamlit
pytest
# Part 2
langgraph, langgraph-checkpoint-sqlite   # (langgraph-checkpoint-postgres later)
langchain-tavily                         # web search fallback
```

---

## 10. Implementation phases (Part 1)

1. **Scaffold.** Folder structure, `settings.py`, `categories.yaml`, `.env.example`, and the LangSmith setup.
2. **Loaders.** One loader per file type, each tested on 2–3 sample files from each folder.
3. **Chunking.** The router plus the per-type strategies. Use `inspect_chunks.py` to tune sizes on samples.
4. **Embeddings.** The dense wrapper, BM25 fitting, and saving its parameters.
5. **Pinecone.** `create_index.py` and the batched upserter with the manifest.
6. **Pipeline and CLI.** Run end to end on a small category first (CloudWay-24, 37 files), then the rest. Resumes go last because they are the largest set.
7. **Streamlit.** The Upload, Preview and Manage pages.
8. **Verification.** Vector counts in Pinecone match the manifest, a quick hybrid query smoke test runs for each category, and the LangSmith traces are reviewed.

**Actual result (first full run):** 2,720 files became 11,716 chunks and 3.53M tokens, for about $0.07 in embeddings, with 0 failures. Per category:

| Category | Files | Chunks |
|---|---:|---:|
| cv | 2,484 | 10,970 |
| banking | 71 | 206 |
| education | 40 | 172 |
| technical | 38 | 134 |
| aviation | 37 | 119 |
| automotive | 50 | 115 |

**Status (2026-10-15):** Part 1 is complete (phases 1–8). Part 2 (chat) is built: the LangGraph flow, memory and history, the Tavily fallback, and one Streamlit app with two tabs, Chat and Ingestion.

Part 2 differs from the plan in five ways:
- **One combined first step.** Contextualising the question and routing it are a single structured LLM call (`analyze`), which saves one round trip per question.
- **Sources stored separately.** An answer's sources are kept in graph state keyed by message id, not on the message itself, so they are never sent back to the LLM.
- **Citation tags stripped from history.** Tags from earlier answers are removed before the history is sent again, because the model otherwise reuses old numbers.
- **Only cited sources shown.** An answer that cites nothing shows no sources.
- **Re-ranking (added later).** Retrieval fetches 30 hybrid candidates, Pinecone's hosted `bge-reranker-v2-m3` re-orders them, and the top 8 are kept; the grading step still filters after that. Results on 39 questions (`eval/retrieval_questions.yaml`, category filter on):

  | Metric | Hybrid only | Re-ranked |
  |---|---|---|
  | hit@1 | 0.90 | 0.92 |
  | hit@3 | 0.97 | 1.00 |
  | MRR | 0.94 | 0.96 |

  Re-ranking costs about 1 s and 1 rerank unit per search. The gain comes from the resumes; the small document categories were already nearly perfect without it.

**Added after the first build:** prompt management and guardrails.

- **Prompts.** All prompts are YAML files in `prompts/`, loaded and checked by `src/common/prompts.py`.
- **Guardrails, in layers:**
  - a free pre-check for length and injection patterns;
  - an LLM input check that runs in parallel with `analyze`;
  - fixed refusals for blocked messages;
  - grounding rules in the answer prompt;
  - removal of invalid citations after each answer.
- **Effect on web search.** Off-topic questions are now refused instead of sent to web search, so Tavily is used only for in-scope questions about the same sectors.

**Deviations from the plan above:**

- **PDF parsing.** Bank PDFs use PyMuPDF's layout model. Its headings and tables are far better, at about 2 s per page, so it runs in one dedicated process. Set `PDF_LAYOUT_MODEL=false` for the fast heuristic parser instead.
- **Chunk cache.** Chunks are cached in `artifacts/chunk_cache/`, so the corpus-wide BM25 fit and later re-runs don't re-parse files.
- **Sparse vector cap.** Sparse vectors are capped at 1,000 non-zero values, Pinecone's limit.
- **OCR.** None of the PDFs is actually scanned; the pages without text are blank pages. OCR stays available for future uploads once Tesseract is installed.

## Part 2 (later)

**Framework decision:** LangChain + **LangGraph** + LangSmith, all in one ecosystem. LangGraph orchestrates the retrieval agent: routing a query to a category, retrieving, grading the retrieved chunks, rewriting the query and retrying, then generating the answer. The Part 1 retriever is plugged into the graph as a node or tool, unchanged.

Hybrid retriever (alpha tuning plus a category filter chosen automatically by a query router), optional reranking (Cohere or Pinecone hosted rerank), an answer chain with citations from the metadata, a Streamlit chat page, and LangSmith evaluation sets for each category.

### Chat memory and history

**Goals:**
- Within a conversation, the assistant remembers earlier messages, so follow-up questions work.
- Conversations survive an app restart.
- The user can see a list of all past conversations, open one, continue it, rename it or delete it.

**1. Short-term memory (per conversation) uses a LangGraph checkpointer.**
- Each conversation has a `thread_id`. Every graph run is called with `config={"configurable": {"thread_id": ...}}`.
- The graph state holds `messages` with the `add_messages` reducer. After each step, the checkpointer saves the state to `artifacts/chat.db` through `SqliteSaver`, so earlier messages load automatically on the next turn and after a restart.
- **Storage.** SQLite now, which suits one user locally. Move to `PostgresSaver` for several users or a deployment. The code stays the same; only the checkpointer setup changes.

**2. Follow-up questions are rewritten before retrieval.**
- A question like "what about his education?" can't be searched in Pinecone on its own.
- The first graph node, `contextualize`, uses the chat history to rewrite the latest question into a standalone one ("What is John Doe's education?").
- The rewritten question is used for retrieval. The original message stays in the history.

**3. The context window is managed so long chats keep working.**
- The full history is always stored.
- What is sent to the LLM is limited: the last N messages (trimmed by tokens with `trim_messages`, about 3k tokens), plus a running **summary** of anything older.
- A `summarize` node updates that summary once a conversation passes about 20 messages.

**4. A conversation list powers the history screen.**
- The checkpointer stores messages but isn't built for listing conversations, so a small `conversations` table sits in the same `chat.db`:
  - `thread_id`
  - `title` (generated by the LLM from the first question)
  - `created_at`, `updated_at`
  - `message_count`
  - later, `user_id`
- To open a conversation, its messages are read with `graph.get_state(config).values["messages"]`.
- To delete one, both the row and the thread's checkpoints are removed.

**5. Sources are saved with answers.** Each AI answer stores its citations (file, page or slide, category) in message metadata, so reopened conversations still show where answers came from.

**6. Streamlit chat page (`4_Chat.py`).**
- **Sidebar:** a "New chat" button and past conversations, newest first. Click one to open it; rename and delete buttons sit beside each.
- **Main area:** the full message history with `st.chat_message`, answers streamed from the graph, and the cited sources in an expander under each answer.
- `st.session_state` only holds the current `thread_id`. Everything else is loaded from `chat.db`, so a page refresh loses nothing.

**7. LangSmith.** Each run is tagged with `thread_id` as metadata, so LangSmith groups all turns of one conversation in its Threads view.

**8. Optional later: long-term memory across conversations.** The LangGraph `Store` (`SqliteStore` or `PostgresStore`) can remember facts about the user between conversations, such as "prefers short answers" or "works in aviation". This isn't needed for "remember the last message" or showing history, so it isn't part of the first version.

### Web search with Tavily

**What Tavily is.** Tavily is a web search API built for LLM apps and agents. A normal search API returns links and snippets. Tavily returns cleaned page content, relevance scores and, optionally, a short answer, which can go straight into an LLM prompt. It also has **Extract** (get clean text from given URLs) and **Crawl** (walk a website). LangChain supports it through the `langchain-tavily` package, so it plugs into LangGraph as a node or tool.

**How we use it: a web fallback in the chat graph (Corrective RAG pattern).**
- When the `grade` step finds the Pinecone chunks aren't relevant enough, even after query rewrites, the graph calls Tavily instead of answering "I don't know".
- When the router decides the question needs **current or external information** that our documents can't hold, the graph goes straight to Tavily. Examples: "latest aviation safety regulations", "current RBI repo rate", "what is Kubernetes 1.31's new feature".
- Web results are passed to `generate` together with any Pinecone chunks. Each answer **labels its sources** clearly: "From your documents" (file and page) versus "From the web" (URL).

**Rules (enforced in the graph, not left to the LLM):**
1. **Internal documents first.** Tavily is only a fallback or for clearly external questions. It never replaces Pinecone results that pass grading.
2. **No web search for the `cv` category.** Candidate names and details must never be sent to an external search API. The router blocks Tavily whenever the question is about resumes or mentions a candidate.
3. **Watch out for name collisions.** Our companies (ZX Bank, Aventro Motors, CloudWay-24 and so on) may not exist online, or may share a name with a real company. Web results about them must not be presented as facts about our documents. The prompt tells the LLM this, and web results are labelled separately.
4. **User control.** A "Allow web search" toggle on the Streamlit chat page, on by default. If it's off, the graph never calls Tavily.
5. **Limits.** Settings: `TAVILY_MAX_RESULTS=5`, `search_depth="basic"` (use "advanced" only when needed; it costs more credits), and optional `include_domains` or `exclude_domains` for trusted sources. Calls are traced in LangSmith, so credit usage per conversation is visible.
6. **Saved with the chat.** The web sources used are stored with the AI message like other citations, so they still show when an old conversation is reopened.

**Optional later: ingestion from the web.** Tavily Extract or Crawl could pull public web pages into Pinecone under a `web` category, using the HTML loader and chunker from Part 1. This isn't needed now, because all our sources are local files.

**Cost.** Tavily has a free monthly credit allowance (around 1,000 credits at the time of writing; check current pricing). A basic search costs 1 credit. Because it's only used as a fallback, normal use should stay within the free tier.

**New settings:** `TAVILY_API_KEY`, `WEB_SEARCH_ENABLED=true`, `TAVILY_MAX_RESULTS=5`, `TAVILY_SEARCH_DEPTH=basic`.
**New file:** `src/chat/tools/web_search.py` (Tavily wrapper with the rules above).
**New dependency:** `langchain-tavily`.

**Graph flow:**

```
contextualize -> route_category
     needs internal docs -> retrieve (hybrid) -> grade
           grade OK  -> generate -> (summarize if long) -> END
           grade bad -> rewrite -> retrieve (max 2 retries)
                        still bad -> web_search (Tavily)* -> generate
     needs external/current info -> web_search (Tavily)* -> generate

* skipped when the category is cv, or web search is turned off; then generate says
  the documents don't contain the answer.
```

Every step is saved by the checkpointer under the conversation's `thread_id`.

---

## Decisions (confirmed)

1. The dense embedding dimension is **768**.
2. CloudWay-24 is an **aviation** company, so its category is `aviation`. Velvera Technologies stays `technical`.
3. **OCR is applied automatically** to any PDF page with no extractable text, such as a scanned resume.
4. Hybrid search uses a **single index** (dotproduct, dense plus sparse values in each record). The reasoning is in `PLAN_LLAMAINDEX.md`, section 7.

An alternative plan that uses LlamaIndex for parsing and chunking is in `PLAN_LLAMAINDEX.md`.

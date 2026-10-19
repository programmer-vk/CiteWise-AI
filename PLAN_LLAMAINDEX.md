# Multi-Sector RAG System: LlamaIndex Ingestion Plan

This is an alternative to `PLAN.md`. Here **LlamaIndex** handles file structuring: reading files, parsing them and chunking them into nodes. The rest of the stack stays the same: OpenAI embeddings at 768 dimensions, BM25 sparse vectors, a single hybrid Pinecone index, LangSmith tracing and a Streamlit UI. LangChain is still used in Part 2 for the retrieval and chat chain.

Confirmed decisions: 768 dimensions; CloudWay-24 is `aviation`; OCR when needed; a single index.

---

## 1. Why LlamaIndex for file structuring

LlamaIndex is built around documents and nodes. It gives us these out of the box:

| Need | LlamaIndex component | What we would write ourselves in the LangChain plan |
|---|---|---|
| Per-type readers | `SimpleDirectoryReader` with a `file_extractor` map | `loaders/registry.py` |
| Heading-aware splitting | `MarkdownNodeParser`, `HTMLNodeParser` | `structure_aware.py` |
| Tables kept whole | `MarkdownElementNodeParser` (or LlamaParse) | `table_handler.py` |
| Parent-child chunks | `HierarchicalNodeParser` with `AutoMergingRetriever` | `resume_chunker.py` (partly) |
| Skipping unchanged files and replacing changed ones | `IngestionPipeline` with a docstore and `DocstoreStrategy.UPSERTS` | `manifest.py` |
| Reusing results of repeated steps | `IngestionCache` | (none) |
| Node relationships (previous, next, parent, source) | Built into `TextNode` | Manual `chunk_index` |
| Hybrid Pinecone store | `PineconeVectorStore(add_sparse_vector=True)` | `upserter.py` |

**Trade-off.** We get less custom code but more framework behaviour to understand. Using LlamaIndex for ingestion and LangChain for retrieval means two frameworks; section 6 covers how to keep the Pinecone data readable by both.

---

## 2. Folder structure

```
rag-system/
├── .env.example                   # OPENAI_API_KEY, PINECONE_API_KEY, LANGSMITH_*, LLAMA_CLOUD_API_KEY (optional)
├── requirements.txt
├── PLAN.md                        # LangChain-only plan
├── PLAN_LLAMAINDEX.md             # this plan
│
├── config/
│   ├── settings.py                # pydantic-settings: models, dims, chunk sizes, index, alpha
│   └── categories.yaml            # folder -> category, parser overrides per category
│
├── data/                          # source documents (existing)
│
├── src/
│   ├── common/
│   │   ├── logging.py
│   │   ├── tracing.py             # LangSmith: OpenTelemetry instrumentation for LlamaIndex + @traceable
│   │   └── utils.py               # hashing, tiktoken counts, retry
│   │
│   ├── ingestion/
│   │   ├── discovery.py           # walk data/, resolve category, build the file list
│   │   │
│   │   ├── readers/               # LlamaIndex BaseReader subclasses -> Document objects
│   │   │   ├── registry.py        # extension -> reader map for SimpleDirectoryReader(file_extractor=...)
│   │   │   ├── pdf_reader.py      # pymupdf4llm -> markdown per page, OCR fallback for scanned pages
│   │   │   ├── resume_reader.py   # PDF -> one Document per resume with detected sections
│   │   │   ├── html_reader.py     # BeautifulSoup clean -> markdown
│   │   │   ├── docx_reader.py     # mammoth -> markdown (headings + tables)
│   │   │   ├── pptx_reader.py     # python-pptx -> one Document per slide (title, bullets, tables, notes)
│   │   │   └── llamaparse_reader.py  # OPTIONAL: LlamaParse cloud for hard PDFs, PPTX and tables
│   │   │
│   │   ├── transformations/       # TransformComponent subclasses used by IngestionPipeline
│   │   │   ├── cleaner.py         # whitespace, unicode, repeated header and footer removal
│   │   │   ├── node_parsers.py    # builds the parser for each file type (section 4)
│   │   │   ├── resume_parser.py   # CV summary node plus section nodes, CV metadata fields
│   │   │   ├── slide_merger.py    # merges tiny neighbouring slide nodes
│   │   │   ├── context_header.py  # adds "[Category] Title > Section" to the text used for embedding
│   │   │   └── metadata_enricher.py  # category, file_id, ingested_at, token_count, flattens metadata
│   │   │
│   │   ├── embeddings/
│   │   │   ├── dense.py           # OpenAIEmbedding(model="text-embedding-3-small", dimensions=768)
│   │   │   └── sparse_bm25.py     # BM25 encoder wrapped as a LlamaIndex sparse embedding
│   │   │
│   │   ├── store/
│   │   │   ├── pinecone_store.py  # create the index, PineconeVectorStore(add_sparse_vector=True)
│   │   │   └── docstore.py        # persisted docstore + IngestionCache (replaces manifest.db)
│   │   │
│   │   └── pipeline.py            # builds IngestionPipeline per file type; run(files, category)
│   │
│   └── retrieval/                 # PART 2 (LangChain, placeholder)
│
├── scripts/
│   ├── create_index.py
│   ├── fit_sparse.py              # fit BM25 on the parsed nodes -> artifacts/bm25_params.json
│   ├── ingest.py                  # --category / --all / --path / --dry-run / --force
│   └── inspect_nodes.py           # print or export nodes and metadata for a file
│
├── app/                           # Streamlit (same pages as PLAN.md)
│   ├── streamlit_app.py
│   └── pages/
│       ├── 1_Upload_and_Ingest.py
│       ├── 2_Node_Preview.py
│       └── 3_Manage_Index.py
│
├── artifacts/                     # gitignored
│   ├── bm25_params.json
│   ├── docstore/                  # LlamaIndex SimpleDocumentStore (or Redis later)
│   └── ingestion_cache/
│
└── tests/
```

---

## 3. Pipeline flow

```
discovery (folder -> category)
  -> SimpleDirectoryReader(file_extractor = our readers)   => Documents (+ file metadata)
  -> IngestionPipeline(
        transformations = [
          Cleaner,
          <node parser chosen by file type>,
          SlideMerger / ResumeParser (when relevant),
          MetadataEnricher,
          ContextHeader,
          OpenAIEmbedding(768),
        ],
        docstore = persisted docstore,      # skips unchanged files and replaces changed ones
        docstore_strategy = UPSERTS,
        cache = IngestionCache,
        vector_store = PineconeVectorStore(add_sparse_vector=True, sparse_embedding_model=BM25),
     )
  -> Pinecone (single hybrid index)
```

- **Document ID.** Each Document's `doc_id` is set to `{category}:{relative_path}`. The docstore compares hashes against it, so re-running skips unchanged files. A changed file has its old nodes deleted in Pinecone before the new ones are inserted.
- **Pipelines per file type.** One pipeline is built per file type, because the parser differs by type. They share the docstore, the cache and the vector store.
- **Parallel runs.** `pipeline.run(num_workers=N)` parallelises the work. This matters for the 2,484 resumes.

---

## 4. Chunking with LlamaIndex parsers

The principles are the same as `PLAN.md`: split on document structure first, then by size (about 500 tokens with about 60 tokens of overlap), add a context header to each chunk, and never split tables.

| Category / type | Reader | Node parsing |
|---|---|---|
| `banking` (PDF) | `pdf_reader`: pymupdf4llm turns pages into markdown. Pages with no text layer are OCR'd with Tesseract (through PyMuPDF OCR). LlamaParse is optional for complex tables. | `MarkdownElementNodeParser` keeps tables as their own nodes, then `SentenceSplitter(chunk_size=512, chunk_overlap=64)` handles long text sections. Each node keeps `page_start` and `page_end`. |
| `cv` (PDF) | `resume_reader`: extracts text (OCR fallback) and detects sections. | `resume_parser` makes one `cv_summary` node (name, title, years of experience, skills) as the parent, plus one child node per section, linked with `NodeRelationship.PARENT` and `CHILD`. `candidate_name`, `skills` and `years_experience` go into metadata. |
| `automotive` (HTML) | `html_reader`: clean, then convert to markdown. | `MarkdownNodeParser` (headings H1–H3), then `SentenceSplitter(512, 64)`. |
| `education` (DOCX) | `docx_reader`: mammoth turns heading styles into markdown. | `MarkdownNodeParser`, then `SentenceSplitter(512, 64)`. Tables go through `MarkdownElementNodeParser`. |
| `aviation` (PPTX) | `pptx_reader`: one Document per slide with title, bullets, tables and speaker notes. | No splitting; one node per slide. `slide_merger` joins neighbouring slides under about 80 tokens, and `slide_number` and `deck_title` are added. |
| `technical` (MD) | Built-in `MarkdownReader`, or a plain read with front-matter parsed into metadata. | `MarkdownNodeParser`, then `SentenceSplitter(512, 64)`. Code blocks are kept whole. |

**Optional extras (off by default for cost):**
- `SemanticSplitterNodeParser` for long unstructured prose. It splits where the embedding similarity between sentences drops.
- `TitleExtractor` and `QuestionsAnsweredExtractor`. They generate metadata with an LLM, which improves retrieval but costs one LLM call per node.
- **LlamaParse** (LlamaCloud, paid) for the hardest PDFs and PPTX files. It handles complex tables, layout and OCR better than local parsers.

**Context header.** The header is added to the text that is embedded, but the stored `text` stays clean. In LlamaIndex this uses `excluded_embed_metadata_keys` and `metadata_template` on each node, so no text is duplicated.

---

## 5. Embeddings and the Pinecone index

- **Dense.** `llama_index.embeddings.openai.OpenAIEmbedding(model="text-embedding-3-small", dimensions=768, embed_batch_size=100)`.
- **Sparse.** BM25 fitted on the corpus with `pinecone-text`, wrapped as a LlamaIndex sparse embedding class and passed to `PineconeVectorStore` as `sparse_embedding_model`. (Check the exact parameter name for the installed `llama-index-vector-stores-pinecone` version in phase 1.) Pinecone's hosted `pinecone-sparse-english-v0` is a config-switch alternative.
- **Index.** Serverless, `dimension=768`, `metric="dotproduct"`, one namespace, categories separated by a `category` metadata filter.
- **Metadata.** The same schema as `PLAN.md` section 6, flattened, because Pinecone only accepts strings, numbers, booleans and lists of strings. Use `flat_metadata=True`.

---

## 6. Keeping the index readable by LangChain (Part 2)

By default LlamaIndex stores each node as a JSON blob in a `_node_content` metadata field. LangChain's `PineconeVectorStore` expects the text in a plain `text` field. To keep the index usable from both frameworks:

1. `metadata_enricher` also writes a flat `text` field with the clean chunk text.
2. All filter fields (`category`, `source_file`, and so on) are kept as top-level flat keys.
3. A phase 1 test checks that one upserted record can be read by both LlamaIndex and LangChain retrievers.

If this becomes awkward, the fallback is to use LlamaIndex only up to node creation, and upsert the nodes with our own small Pinecone upserter, as in `PLAN.md`.

---

## 7. Single hybrid index vs separate dense and sparse indexes

Pinecone supports two ways to do hybrid search.

**Option A: single hybrid index (chosen).** Each record holds a dense vector plus `sparse_values`. The index must use `metric="dotproduct"`. One query sends both vectors, and Pinecone returns one ranked list. The dense/sparse balance (`alpha`) is applied on the client by scaling the two vectors before the query.

**Option B: separate indexes.** One dense index (any metric, such as cosine) and one sparse index (`vector_type="sparse"`). Each query goes to both indexes, and the two result lists are merged in our code, for example with Reciprocal Rank Fusion or a reranker.

| | Single hybrid index | Separate dense + sparse indexes |
|---|---|---|
| Queries per search | 1 | 2, plus merging in our code |
| Upserts per chunk | 1 record | 2 records, which must stay in sync |
| Deleting or updating a file | One set of IDs | Two indexes to update together |
| Dense metric | dotproduct only (fine for OpenAI's normalised embeddings, where dotproduct equals cosine) | Any metric |
| Sparse-only (keyword-only) search | Not really; sparse always rides with dense | Yes |
| Tuning the balance | `alpha` per query | Fusion weights or rerank per query |
| Pinecone hosted embedding and reranking features | Limited | Full support |
| Framework support | Native in LangChain `PineconeHybridSearchRetriever` and LlamaIndex `PineconeVectorStore(add_sparse_vector=True)` | Needs custom merge code in both |
| Cost | One index | Two indexes (two sets of storage and read units) |
| When it wins | Small to medium corpus, one team, simplicity | Very large scale, independent scaling, keyword-only search needed |

**Why single is right for this project:**

- **Size.** About 3,000 files, roughly 30–60k chunks. That is well within what one serverless index handles, so separate indexes' scaling advantage doesn't apply.
- **Consistency.** Each chunk's dense and sparse vectors live in one record, so they can never get out of sync. That matters because the Streamlit UI adds and deletes files.
- **Less code.** Both LangChain and LlamaIndex support it natively, so no custom fusion code is needed.
- **No loss for our model.** OpenAI embeddings are normalised, so dotproduct gives the same ranking as cosine.
- **Simple tuning.** One `alpha` per query, which a Part 2 router can set by category. Keyword-heavy searches, such as CV skills or bank product codes, get a lower alpha (more sparse weight); conceptual questions get a higher alpha.

**Limits to keep in mind:**

- Pinecone accepts at most 1,000 non-zero sparse values per record. BM25 on 500-token chunks stays well under this.
- Pure keyword-only search isn't possible. Setting alpha close to 0 approximates it.
- If we later need Pinecone's hosted-only features, or the corpus grows into the millions of chunks, we can move to separate indexes. Because chunk IDs are deterministic, the migration is a re-upsert, not a redesign.

---

## 8. LangSmith with LlamaIndex

LlamaIndex does not report to LangSmith natively. There are two ways to connect them:

1. **OpenTelemetry (recommended).** `openinference-instrumentation-llama-index` traces LlamaIndex steps and sends them to LangSmith's OpenTelemetry endpoint. Pipeline steps, embedding calls and node counts then appear in the `rag-ingestion` project.
2. **Wrapping.** Our own functions (`pipeline.run`, readers, upsert) are wrapped with LangSmith's `@traceable`. This is simpler and coarser.

The plan uses both: OpenTelemetry for LlamaIndex's internal steps and `@traceable` for our own step boundaries.

---

## 9. Dependencies

```
llama-index-core
llama-index-readers-file
llama-index-embeddings-openai
llama-index-vector-stores-pinecone
llama-parse                         # optional
pinecone, pinecone-text
pymupdf, pymupdf4llm, pytesseract (+ Tesseract installed on Windows)
beautifulsoup4, markdownify, mammoth, python-pptx
langsmith, openinference-instrumentation-llama-index, opentelemetry-exporter-otlp
langchain, langchain-openai, langchain-pinecone   # Part 2
tiktoken, pydantic-settings, pyyaml, tenacity, tqdm
streamlit, pytest
```

**OCR note.** Tesseract has to be installed separately on Windows (UB-Mannheim build), and its path set in `.env`. If installing it is a problem, LlamaParse can do OCR in the cloud instead.

---

## 10. Implementation phases (Part 1)

1. **Scaffold.** Settings, `categories.yaml`, `.env`, and LangSmith via OpenTelemetry. Includes a check that a LlamaIndex-written record can be read by LangChain (section 6).
2. **Readers.** One reader per type, including OCR detection, tested on samples from each folder.
3. **Node parsing.** Parsers per type, the resume parser and the slide merger. Use `inspect_nodes.py` to tune chunk sizes.
4. **Embeddings.** OpenAI at 768 dimensions, BM25 fitting and the sparse wrapper.
5. **Pinecone.** Create the index; set up the `IngestionPipeline` with the docstore and the vector store.
6. **End to end.** Run on `aviation` (37 files) first, then the other categories, then `cv` last.
7. **Streamlit.** Upload, preview and manage pages, all calling `pipeline.py`.
8. **Verification.** The docstore count matches Pinecone, a hybrid smoke query runs per category, and the LangSmith traces are reviewed.

---

## 11. LangChain plan vs LlamaIndex plan

| | `PLAN.md` (LangChain) | This plan (LlamaIndex) |
|---|---|---|
| Custom code for parsing and chunking | More | Less |
| Skipping unchanged files and replacing changed ones | Our SQLite manifest | Built-in docstore |
| Parent-child chunks and node relationships | Manual | Built in |
| Frameworks to learn | 1 | 2 (LlamaIndex for ingestion, LangChain for retrieval) |
| LangSmith tracing | Native | Through OpenTelemetry |
| Control over the exact Pinecone record format | Full | Needs care (section 6) |

**Recommendation.** Use LlamaIndex for ingestion if you value its parsers, docstore-based updates and node relationships. Its parsers are noticeably stronger for mixed PDF, DOCX and PPTX collections. Use the LangChain-only plan if you want a single framework and full control. Both plans write to the same single hybrid index and metadata schema, so Part 2 is the same either way.

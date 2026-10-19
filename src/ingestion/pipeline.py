"""Ingestion pipeline: discover -> prepare (load + chunk) -> fit BM25 if needed -> embed -> upsert -> manifest.

Used by both the CLI (scripts/ingest.py) and the Streamlit app.
"""

import contextvars
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from config.categories import CategoryRegistry, get_categories
from config.settings import Settings, get_settings
from src.common.logger import get_logger
from src.common.tracing import configure_tracing, traceable
from src.common.utils import utc_now_iso
from src.ingestion.discovery import discover
from src.ingestion.embeddings.dense import DenseEmbedder
from src.ingestion.embeddings.sparse import SparseEncoder
from src.ingestion.manifest import Manifest
from src.ingestion.models import PreparedFile, SourceFile
from src.ingestion.prepare import prepare_files
from src.ingestion.vectorstore.index_manager import ensure_index
from src.ingestion.vectorstore.upserter import build_records, delete_ids, upsert_records

log = get_logger(__name__)

# Chunks embedded and upserted per unit of work. Files are never split across batches,
# so a file is either fully in Pinecone or recorded as failed.
BATCH_CHUNKS = 300

ProgressFn = Callable[[str, int, int], None]


@dataclass
class IngestOptions:
    categories: list[str] | None = None
    paths: list[Path] | None = None
    limit_per_category: int | None = None
    force: bool = False          # re-ingest files even if unchanged
    dry_run: bool = False        # load + chunk only; no API calls, nothing written to Pinecone
    refit_sparse: bool = False   # refit BM25 on the whole corpus and re-ingest everything
    prune: bool = False          # remove vectors of files that no longer exist on disk
    workers: int | None = None


@dataclass
class IngestReport:
    discovered: int = 0
    unchanged: int = 0
    ingested_files: int = 0
    chunks: int = 0
    tokens: int = 0
    upserted: int = 0
    deleted: int = 0
    pruned_files: int = 0
    sparse_fitted: bool = False
    dry_run: bool = False
    failed: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    unmapped: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    price_per_million: float = 0.0

    @property
    def est_cost_usd(self) -> float:
        return self.tokens / 1_000_000 * self.price_per_million


def _summary(report: IngestReport) -> dict:
    return {k: v for k, v in vars(report).items() if not isinstance(v, list)} | {
        "failed": len(report.failed), "warnings": len(report.warnings)}


def _prepared_summary(prepared: list[PreparedFile]) -> dict:
    return {
        "files": len(prepared),
        "failed": sum(1 for p in prepared if p.error),
        "chunks": sum(len(p.chunks) for p in prepared),
        "tokens": sum(p.token_count for p in prepared),
    }


@traceable(name="prepare_files", process_inputs=lambda i: {"files": len(i["sources"])},
           process_outputs=lambda o: _prepared_summary(o))
def _prepare(sources: list[SourceFile], settings: Settings, workers: int, progress: ProgressFn) -> list[PreparedFile]:
    return prepare_files(
        sources,
        workers=workers,
        cache_dir=settings.chunk_cache_dir,
        on_progress=lambda done, total: progress("prepare", done, total),
    )


@traceable(name="fit_bm25", process_inputs=lambda i: {"documents": len(i["texts"])},
           process_outputs=lambda o: {"fitted": True})
def _fit_sparse(texts: list[str], settings: Settings) -> SparseEncoder:
    encoder = SparseEncoder.fit(texts)
    encoder.save(settings.bm25_params_path)
    return encoder


@traceable(name="embed_and_upsert", run_type="embedding",
           process_inputs=lambda i: {"files": len(i["batch"]), "chunks": sum(len(p.chunks) for p in i["batch"])},
           process_outputs=lambda o: {"upserted": o})
def _embed_and_upsert(batch: list[PreparedFile], dense: DenseEmbedder, sparse: SparseEncoder,
                      index, settings: Settings) -> int:
    chunks = [c for p in batch for c in p.chunks]
    now = utc_now_iso()
    for chunk in chunks:
        chunk.metadata["ingested_at"] = now
    texts = [c.embed_text for c in chunks]
    records = build_records(chunks, dense.embed_documents(texts), sparse.encode_documents(texts))
    return upsert_records(index, records, settings.pinecone_namespace, settings.upsert_batch_size)


def _batches(prepared: list[PreparedFile]) -> list[list[PreparedFile]]:
    batches, current, size = [], [], 0
    for item in prepared:
        if current and size + len(item.chunks) > BATCH_CHUNKS:
            batches.append(current)
            current, size = [], 0
        current.append(item)
        size += len(item.chunks)
    if current:
        batches.append(current)
    return batches


def _replace_stale(index, manifest: Manifest, item: PreparedFile, settings: Settings) -> int:
    """After a successful upsert, delete ids from the file's previous version that weren't overwritten."""
    previous = manifest.get(item.source.rel_path)
    new_ids = {c.id for c in item.chunks}
    stale = [i for i in (previous.chunk_ids if previous else []) if i not in new_ids]
    return delete_ids(index, stale, settings.pinecone_namespace) if stale else 0


def _prune(index, manifest: Manifest, settings: Settings, registry: CategoryRegistry) -> tuple[int, int]:
    files = deleted = 0
    for record in manifest.all():
        path = settings.data_dir / record.rel_path
        if path.exists() and registry.category_for_path(path, settings.data_dir):
            continue
        deleted += delete_ids(index, record.chunk_ids, settings.pinecone_namespace) if record.chunk_ids else 0
        manifest.delete(record.rel_path)
        files += 1
    return files, deleted


def _noop(stage: str, done: int, total: int) -> None:
    pass


def run_ingestion(options: IngestOptions, progress: ProgressFn | None = None,
                  settings: Settings | None = None) -> IngestReport:
    settings = settings or get_settings()
    configure_tracing(settings)
    return _run(options, progress or _noop, settings, get_categories())


@traceable(name="ingestion_run",
           process_inputs=lambda i: {k: str(v) for k, v in vars(i["options"]).items()},
           process_outputs=_summary)
def _run(options: IngestOptions, progress: ProgressFn, settings: Settings, registry: CategoryRegistry) -> IngestReport:
    started = time.perf_counter()
    workers = options.workers or settings.max_workers
    report = IngestReport(dry_run=options.dry_run, price_per_million=settings.embedding_price_per_million)
    manifest = Manifest()

    progress("discover", 0, 1)
    found = discover(settings.data_dir, registry, options.categories, options.paths, options.limit_per_category)
    report.discovered, report.unsupported, report.unmapped = len(found.files), found.unsupported, found.unmapped
    progress("discover", 1, 1)

    need_fit = not options.dry_run and (options.refit_sparse or not settings.bm25_params_path.exists())
    if options.refit_sparse:
        # New BM25 parameters invalidate every stored sparse vector, so everything is re-ingested.
        found = discover(settings.data_dir, registry)
        report.discovered = len(found.files)
    current = manifest.current()
    to_ingest = [f for f in found.files
                 if options.force or options.refit_sparse or not manifest.matches(f, current.get(f.rel_path))]
    report.unchanged = len(found.files) - len(to_ingest)

    sparse = None
    if need_fit:
        # BM25 statistics must describe the whole corpus, not just the files in this run.
        corpus = discover(settings.data_dir, registry).files
        log.info("Fitting BM25 on the full corpus (%d files)", len(corpus))
        corpus_prepared = _prepare(corpus, settings, workers, progress)
        progress("fit_sparse", 0, 1)
        sparse = _fit_sparse([c.embed_text for p in corpus_prepared for c in p.chunks], settings)
        report.sparse_fitted = True
        progress("fit_sparse", 1, 1)
        by_path = {p.source.rel_path: p for p in corpus_prepared}
        prepared = [by_path.get(f.rel_path) or _prepare([f], settings, 1, progress)[0] for f in to_ingest]
    else:
        prepared = _prepare(to_ingest, settings, workers, progress) if to_ingest else []

    for item in prepared:
        report.warnings += [(item.source.rel_path, w) for w in item.warnings]
    ok = [p for p in prepared if not p.error]
    report.chunks = sum(len(p.chunks) for p in ok)
    report.tokens = sum(p.token_count for p in ok)

    if options.dry_run:
        report.failed = [(p.source.rel_path, p.error) for p in prepared if p.error]
        report.elapsed_s = time.perf_counter() - started
        return report

    index = ensure_index(settings)
    for item in prepared:
        if item.error:
            previous = manifest.get(item.source.rel_path)
            manifest.mark_failed(item.source, item.error, previous.chunk_ids if previous else None)
            report.failed.append((item.source.rel_path, item.error))

    if ok:
        dense = DenseEmbedder(settings)
        sparse = sparse or SparseEncoder.load(settings.bm25_params_path)
        batches = _batches([p for p in ok if p.chunks])
        empty = [p for p in ok if not p.chunks]
        for item in empty:
            report.deleted += _replace_stale(index, manifest, item, settings)
            manifest.mark_done(item.source, [], 0, item.warnings)

        total_chunks, done_chunks = report.chunks, 0
        progress("embed_upsert", 0, total_chunks)
        with ThreadPoolExecutor(max_workers=settings.embedding_concurrency) as pool:
            # copy_context keeps each batch's trace nested under this run in LangSmith.
            futures = {
                pool.submit(contextvars.copy_context().run, _embed_and_upsert, batch, dense, sparse, index, settings): batch
                for batch in batches
            }
            for future in as_completed(futures):
                batch = futures[future]
                try:
                    report.upserted += future.result()
                except Exception as exc:  # noqa: BLE001 - record and continue with other batches
                    error = f"{type(exc).__name__}: {exc}"
                    log.error("Batch of %d files failed: %s", len(batch), error)
                    for item in batch:
                        previous = manifest.get(item.source.rel_path)
                        manifest.mark_failed(item.source, error, previous.chunk_ids if previous else None)
                        report.failed.append((item.source.rel_path, error))
                else:
                    for item in batch:
                        report.deleted += _replace_stale(index, manifest, item, settings)
                        manifest.mark_done(item.source, [c.id for c in item.chunks], item.token_count, item.warnings)
                        report.ingested_files += 1
                done_chunks += sum(len(p.chunks) for p in batch)
                progress("embed_upsert", done_chunks, total_chunks)
        report.ingested_files += len(empty)

    if options.prune:
        progress("prune", 0, 1)
        report.pruned_files, pruned_vectors = _prune(index, manifest, settings, registry)
        report.deleted += pruned_vectors
        progress("prune", 1, 1)

    report.elapsed_s = time.perf_counter() - started
    return report

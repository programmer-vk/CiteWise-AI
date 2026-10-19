"""Load + chunk, with no network calls. Kept in its own module so worker processes import little.

Prepared chunks are cached on disk as JSON, keyed by file content, path, category and
chunking settings, so re-runs (and the corpus-wide BM25 fit) don't re-parse unchanged files.
"""

import json
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from config.categories import get_categories
from config.settings import get_settings
from src.common.utils import sha256_text
from src.ingestion.chunking.router import chunk_file, chunk_params
from src.ingestion.loaders.registry import load_file, loader_name
from src.ingestion.models import Chunk, PreparedFile, SourceFile

# Bump when loader or chunker output changes, to invalidate cached chunks.
CHUNKER_VERSION = 2

ProgressFn = Callable[[int, int], None]


def prepare_file(source: SourceFile) -> PreparedFile:
    try:
        loaded = load_file(source)
        chunks = chunk_file(loaded, get_settings(), get_categories().categories.get(source.category))
        warnings = list(loaded.warnings)
        if not chunks:
            warnings.append("no chunks produced")
        return PreparedFile(source=source, chunks=chunks, warnings=warnings)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop the run
        return PreparedFile(source=source, error=f"{type(exc).__name__}: {exc}")


def _cache_file(cache_dir: Path, source: SourceFile) -> Path:
    settings = get_settings()
    key = json.dumps({
        "v": CHUNKER_VERSION,
        "path": source.rel_path,
        "category": source.category,
        "hash": source.file_hash,
        "params": asdict(chunk_params(settings, get_categories().categories.get(source.category))),
        "headers": settings.contextual_headers,
        "layout": settings.pdf_layout_model,
    }, sort_keys=True)
    return cache_dir / f"{sha256_text(key)[:32]}.json"


def _read_cache(cache_dir: Path, source: SourceFile) -> PreparedFile | None:
    path = _cache_file(cache_dir, source)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return PreparedFile(source=source, chunks=[Chunk(**c) for c in data["chunks"]], warnings=data["warnings"])


def _write_cache(cache_dir: Path, prepared: PreparedFile) -> None:
    # Files with errors or warnings (e.g. pages skipped for lack of OCR) are retried next time.
    if prepared.error or prepared.warnings:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = {"chunks": [asdict(c) for c in prepared.chunks], "warnings": prepared.warnings}
    _cache_file(cache_dir, prepared.source).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _uses_layout_model(source: SourceFile) -> bool:
    return get_settings().pdf_layout_model and loader_name(source) == "pdf"


def _run(sources: list[SourceFile], workers: int, report: Callable[[PreparedFile], None]) -> None:
    if workers <= 1 or len(sources) <= 1:
        for source in sources:
            report(prepare_file(source))
        return
    # Layout-model PDFs get one dedicated process: the model is already multi-threaded, and
    # running it in several processes at once oversubscribes the CPU badly.
    heavy = [s for s in sources if _uses_layout_model(s)]
    light = [s for s in sources if not _uses_layout_model(s)]
    with ProcessPoolExecutor(max_workers=1) as heavy_pool, ProcessPoolExecutor(max_workers=workers) as light_pool:
        futures = [heavy_pool.submit(prepare_file, s) for s in heavy]
        futures += [light_pool.submit(prepare_file, s) for s in light]
        for future in as_completed(futures):
            report(future.result())


def prepare_files(
    sources: Iterable[SourceFile],
    workers: int = 1,
    on_progress: ProgressFn | None = None,
    cache_dir: Path | None = None,
) -> list[PreparedFile]:
    """Prepare files (cache first, then in parallel processes). Results keep the input order."""
    sources = list(sources)
    total = len(sources)
    by_path: dict[str, PreparedFile] = {}
    done = 0

    def report(result: PreparedFile, from_cache: bool = False) -> None:
        nonlocal done
        by_path[result.source.rel_path] = result
        if cache_dir and not from_cache:
            _write_cache(cache_dir, result)
        done += 1
        if on_progress:
            on_progress(done, total)

    misses = []
    for source in sources:
        cached = _read_cache(cache_dir, source) if cache_dir else None
        if cached:
            report(cached, from_cache=True)
        else:
            misses.append(source)

    _run(misses, workers, report)
    return [by_path[s.rel_path] for s in sources]

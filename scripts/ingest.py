"""Ingest documents into the Pinecone hybrid index.

    python -m scripts.ingest --dry-run                      # chunk everything, no API calls
    python -m scripts.ingest --category aviation            # one category
    python -m scripts.ingest --all                          # everything (skips unchanged files)
    python -m scripts.ingest --path "data/ZX Bank/Agriculture Loan.pdf"
    python -m scripts.ingest --all --prune                  # also remove vectors of deleted files
    python -m scripts.ingest --all --force                  # re-embed even unchanged files
    python -m scripts.ingest --refit-sparse                 # refit BM25 on the corpus and re-ingest all

The first live run fits BM25 on the whole corpus (all categories) before uploading anything.
"""

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

from config import get_categories, get_settings
from src.ingestion.pipeline import IngestOptions, run_ingestion

STAGE_LABELS = {
    "discover": "Discovering files",
    "prepare": "Loading + chunking",
    "fit_sparse": "Fitting BM25",
    "embed_upsert": "Embedding + upserting chunks",
    "prune": "Pruning deleted files",
}


class Progress:
    def __init__(self):
        self.stage = None
        self.bar = None

    def __call__(self, stage: str, done: int, total: int) -> None:
        if stage != self.stage:
            self.close()
            self.stage = stage
            self.bar = tqdm(total=total, desc=STAGE_LABELS.get(stage, stage), unit="", dynamic_ncols=True)
        self.bar.total = total
        self.bar.n = done
        self.bar.refresh()

    def close(self) -> None:
        if self.bar:
            self.bar.close()
            self.bar = None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--all", action="store_true", help="every mapped folder under DATA_DIR")
    scope.add_argument("--category", action="append", choices=sorted(get_categories().categories),
                       help="category slug (repeatable)")
    scope.add_argument("--path", action="append", type=Path, help="file or folder under DATA_DIR (repeatable)")
    parser.add_argument("--limit", type=int, help="max files per category (for trial runs)")
    parser.add_argument("--dry-run", action="store_true", help="load and chunk only; no API calls")
    parser.add_argument("--force", action="store_true", help="re-ingest files even if unchanged")
    parser.add_argument("--refit-sparse", action="store_true", help="refit BM25 and re-ingest the whole corpus")
    parser.add_argument("--prune", action="store_true", help="delete vectors of files no longer on disk")
    parser.add_argument("--workers", type=int, help="parallel processes for loading/chunking")
    args = parser.parse_args()

    if not (args.all or args.category or args.path or args.dry_run or args.refit_sparse):
        parser.error("choose what to ingest: --all, --category, --path (or --dry-run)")

    options = IngestOptions(
        categories=args.category,
        paths=args.path,
        limit_per_category=args.limit,
        force=args.force,
        dry_run=args.dry_run,
        refit_sparse=args.refit_sparse,
        prune=args.prune,
        workers=args.workers,
    )
    progress = Progress()
    try:
        report = run_ingestion(options, progress)
    finally:
        progress.close()

    settings = get_settings()
    print()
    print("DRY RUN - nothing was sent to OpenAI or Pinecone" if report.dry_run else f"Index: {settings.pinecone_index_name}")
    print(f"Files found:        {report.discovered}")
    print(f"Unchanged (skipped):{report.unchanged:>5}")
    if not report.dry_run:
        print(f"Ingested:           {report.ingested_files}")
    print(f"Failed:             {len(report.failed)}")
    print(f"Chunks:             {report.chunks:,}")
    print(f"Tokens:             {report.tokens:,}  (~${report.est_cost_usd:.4f} embedding cost)")
    if not report.dry_run:
        print(f"Vectors upserted:   {report.upserted:,}")
        print(f"Stale vectors removed: {report.deleted:,}")
        if report.sparse_fitted:
            print(f"BM25 fitted and saved to {settings.bm25_params_path}")
        if args.prune:
            print(f"Pruned files:       {report.pruned_files}")
    print(f"Time:               {report.elapsed_s:.0f}s")

    for path, error in report.failed[:20]:
        print(f"  FAILED  {path}: {error}")
    if len(report.failed) > 20:
        print(f"  ... {len(report.failed) - 20} more failures")
    for path, warning in report.warnings[:10]:
        print(f"  warning {path}: {warning}")
    if len(report.warnings) > 10:
        print(f"  ... {len(report.warnings) - 10} more warnings")
    if report.unsupported:
        print(f"Unsupported files skipped: {len(report.unsupported)}")
    if report.unmapped:
        print(f"Files in unmapped folders skipped: {len(report.unmapped)} (see config/categories.yaml)")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())

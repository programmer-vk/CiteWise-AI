"""Show how files are chunked, without calling any API.

    python -m scripts.inspect_chunks "data/ZX Bank/About ZX Bank Ltd.pdf"
    python -m scripts.inspect_chunks --category aviation --limit 2
    python -m scripts.inspect_chunks --category cv --limit 50 --stats-only
    python -m scripts.inspect_chunks --category banking --export artifacts/banking_chunks.jsonl
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from config import get_categories, get_settings
from src.ingestion.discovery import discover
from src.ingestion.prepare import prepare_files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, help="files or folders under DATA_DIR")
    parser.add_argument("--category", action="append", help="category slug (repeatable)")
    parser.add_argument("--limit", type=int, help="max files per category")
    parser.add_argument("--chars", type=int, default=400, help="characters of each chunk to print")
    parser.add_argument("--stats-only", action="store_true")
    parser.add_argument("--export", type=Path, help="write all chunks to a JSONL file")
    parser.add_argument("--workers", type=int, default=get_settings().max_workers)
    args = parser.parse_args()

    settings = get_settings()
    found = discover(settings.data_dir, get_categories(), args.category, args.paths or None, args.limit)
    if not found.files:
        print("No files matched.", file=sys.stderr)
        return 1

    prepared = prepare_files(found.files, workers=args.workers)
    sizes: list[int] = []
    by_type: dict[str, int] = {}
    export = args.export.open("w", encoding="utf-8") if args.export else None
    try:
        for item in prepared:
            if not args.stats_only:
                print(f"\n=== {item.source.rel_path}  [{item.source.category}]  {len(item.chunks)} chunks")
            if item.error:
                print(f"  ERROR: {item.error}")
            for warning in item.warnings:
                print(f"  warning: {warning}")
            for chunk in item.chunks:
                sizes.append(chunk.token_count)
                ctype = chunk.metadata.get("chunk_type", "text")
                by_type[ctype] = by_type.get(ctype, 0) + 1
                if export:
                    export.write(json.dumps({"id": chunk.id, "embed_text": chunk.embed_text, "metadata": chunk.metadata}, ensure_ascii=False) + "\n")
                if args.stats_only:
                    continue
                meta = chunk.metadata
                where = ""
                if "page_start" in meta:
                    where = f" p{meta['page_start']}-{meta['page_end']}"
                elif "slide_start" in meta:
                    where = f" slides {meta['slide_start']}-{meta['slide_end']}"
                print(f"\n--- {chunk.id}  {chunk.token_count} tok  {ctype}{where}  table={meta.get('has_table', False)}")
                print(f"    context: {meta['context']}")
                body = chunk.text if len(chunk.text) <= args.chars else chunk.text[: args.chars] + " ..."
                print("    " + body.replace("\n", "\n    "))
    finally:
        if export:
            export.close()

    failed = sum(1 for p in prepared if p.error)
    print(f"\nFiles: {len(prepared)} ({failed} failed)   Chunks: {len(sizes)}   By type: {by_type}")
    if sizes:
        spread = ""
        if len(sizes) >= 10:
            q = statistics.quantiles(sizes, n=10)
            spread = f"p10 {q[0]:.0f}  p90 {q[8]:.0f}  "
        print(f"Tokens per chunk: min {min(sizes)}  median {statistics.median(sizes):.0f}  {spread}"
              f"max {max(sizes)}   total {sum(sizes):,}")
        cost = sum(sizes) / 1e6 * settings.embedding_price_per_million
        print(f"Estimated embedding cost: ${cost:.4f}")
    if found.unsupported:
        print(f"Unsupported files skipped: {len(found.unsupported)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

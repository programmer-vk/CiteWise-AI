"""Fit BM25 on the whole corpus and save it to artifacts/bm25_params.json.

    python -m scripts.fit_sparse

ingest.py does this automatically on its first live run. Run this directly only to inspect
the fit; after refitting, vectors already in Pinecone carry the old sparse values, so use
`python -m scripts.ingest --refit-sparse` to refit and re-ingest in one step.
"""

import sys

from tqdm import tqdm

from config import get_categories, get_settings
from src.ingestion.discovery import discover
from src.ingestion.embeddings.sparse import SparseEncoder
from src.ingestion.prepare import prepare_files


def main() -> int:
    settings = get_settings()
    files = discover(settings.data_dir, get_categories()).files
    with tqdm(total=len(files), desc="Loading + chunking") as bar:
        prepared = prepare_files(files, workers=settings.max_workers, cache_dir=settings.chunk_cache_dir,
                                 on_progress=lambda done, total: bar.update(done - bar.n))
    texts = [c.embed_text for p in prepared for c in p.chunks]
    SparseEncoder.fit(texts).save(settings.bm25_params_path)
    print(f"BM25 fitted on {len(texts):,} chunks from {len(files)} files -> {settings.bm25_params_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

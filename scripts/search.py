"""Try a hybrid search against the index.

    python -m scripts.search "How many seats does the A350 have?" --category aviation
    python -m scripts.search "python developer with AWS experience" --category cv --alpha 0.5
    python -m scripts.search "home loan eligibility" --top-k 3 --alpha 1.0     # dense only
"""

import argparse
import sys

from config import get_categories
from src.retrieval.hybrid_retriever import HybridSearcher


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--category", action="append", choices=sorted(get_categories().categories))
    parser.add_argument("--alpha", type=float, help="1.0 = semantic only, 0.0 = keyword only (default from settings)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chars", type=int, default=300)
    parser.add_argument("--no-rerank", action="store_true", help="hybrid order only, skip the re-ranker")
    args = parser.parse_args()

    hits = HybridSearcher().search(args.query, top_k=args.top_k, alpha=args.alpha, categories=args.category,
                                   rerank=not args.no_rerank)
    if not hits:
        print("No results.")
        return 1
    how = f"re-ranked from {hits.candidates} candidates" if hits.reranked else "hybrid order (no re-ranking)"
    print(f"{len(hits)} results, {how}")
    for rank, hit in enumerate(hits, start=1):
        meta = hit.metadata
        where = meta.get("source_path", "")
        if "page_start" in meta:
            where += f" (p{int(meta['page_start'])}-{int(meta['page_end'])})"
        elif "slide_start" in meta:
            where += f" (slides {int(meta['slide_start'])}-{int(meta['slide_end'])})"
        scores = f"rerank={hit.rerank_score:.3f} hybrid={hit.retrieval_score:.3f}" if hit.rerank_score is not None \
            else f"hybrid={hit.score:.3f}"
        print(f"\n#{rank}  {scores}  {where}")
        print(f"    {meta.get('context', '')}")
        text = hit.text if len(hit.text) <= args.chars else hit.text[: args.chars] + " ..."
        print("    " + text.replace("\n", "\n    "))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Measure retrieval quality with and without re-ranking.

    python -m scripts.eval_retrieval                  # category filter on (as the chat router does)
    python -m scripts.eval_retrieval --no-filter      # search all categories (harder)

For each question in eval/retrieval_questions.yaml, fetches RERANK_CANDIDATES hybrid results once,
then scores two rankings of the top RETRIEVAL_TOP_K:
  hybrid    = Pinecone's order
  reranked  = the same candidates re-ordered by the cross-encoder
Metrics: hit@1, hit@3, hit@K (an expected file appears in the top n) and MRR (1 / rank of the first hit).
Costs one embedding call and one rerank unit per question.
"""

import argparse
import sys
import time
from pathlib import Path

import yaml

from config import PROJECT_ROOT, get_settings
from src.retrieval.hybrid_retriever import HybridSearcher

EVAL_FILE = PROJECT_ROOT / "eval" / "retrieval_questions.yaml"


def first_hit_rank(files: list[str], expected: set[str]) -> int | None:
    for rank, name in enumerate(files, start=1):
        if name in expected:
            return rank
    return None


def summarise(ranks: list[int | None], k: int) -> dict:
    n = len(ranks)
    return {
        "hit@1": sum(1 for r in ranks if r and r <= 1) / n,
        "hit@3": sum(1 for r in ranks if r and r <= 3) / n,
        f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n,
        "MRR": sum(1 / r for r in ranks if r and r <= k) / n,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-filter", action="store_true", help="don't restrict search to the question's category")
    parser.add_argument("--file", type=Path, default=EVAL_FILE)
    args = parser.parse_args()

    settings = get_settings()
    k, candidates = settings.retrieval_top_k, settings.rerank_candidates
    questions = yaml.safe_load(args.file.read_text(encoding="utf-8"))["questions"]
    searcher = HybridSearcher(settings)
    if searcher.reranker is None:
        print("Re-ranking is disabled (RERANK_ENABLED=false); nothing to compare.")
        return 1

    hybrid_ranks, rerank_ranks, pool_hits, latencies = [], [], 0, []
    print(f"{len(questions)} questions · top {k} from {candidates} candidates · model {settings.rerank_model} · "
          f"category filter {'off' if args.no_filter else 'on'}\n")
    print(f"{'hybrid':>6} {'rerank':>6}  question")
    for item in questions:
        expected = set(item["expected"])
        categories = None if args.no_filter else [item["category"]]
        pool = searcher.search(item["question"], top_k=candidates, categories=categories, rerank=False)
        if any(h.metadata.get("source_file") in expected for h in pool):
            pool_hits += 1

        started = time.perf_counter()
        ranking = searcher.reranker.rerank(item["question"], [h.metadata.get("context", "") + "\n" + h.text for h in pool], k)
        latencies.append(time.perf_counter() - started)

        hybrid_files = [h.metadata.get("source_file") for h in pool[:k]]
        rerank_files = [pool[i].metadata.get("source_file") for i, _ in ranking]
        h_rank, r_rank = first_hit_rank(hybrid_files, expected), first_hit_rank(rerank_files, expected)
        hybrid_ranks.append(h_rank)
        rerank_ranks.append(r_rank)
        print(f"{h_rank or '-':>6} {r_rank or '-':>6}  {item['question']}")

    hybrid, reranked = summarise(hybrid_ranks, k), summarise(rerank_ranks, k)
    print(f"\n{'metric':<8} {'hybrid':>8} {'reranked':>9}")
    for metric in hybrid:
        print(f"{metric:<8} {hybrid[metric]:>8.2f} {reranked[metric]:>9.2f}")
    print(f"\nExpected file within the {candidates} candidates (best possible hit@{k}): "
          f"{pool_hits}/{len(questions)}")
    print(f"Rerank latency: median {sorted(latencies)[len(latencies) // 2]:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Create the Pinecone hybrid index (or verify it), then print its stats.

    python -m scripts.create_index
"""

import sys

from config import get_settings
from src.ingestion.vectorstore.index_manager import ensure_index, index_stats


def main() -> int:
    settings = get_settings()
    ensure_index(settings)
    stats = index_stats(settings)
    print(f"Index '{settings.pinecone_index_name}' ready: dimension={stats['dimension']}, "
          f"metric={settings.pinecone_metric}, vectors={stats['total_vectors']}")
    for namespace, count in stats["namespaces"].items():
        print(f"  namespace '{namespace or '(default)'}': {count} vectors")
    return 0


if __name__ == "__main__":
    sys.exit(main())

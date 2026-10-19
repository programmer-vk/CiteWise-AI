"""BM25 sparse vectors (pinecone-text), fitted on our own corpus."""

from pathlib import Path

from pinecone_text.sparse import BM25Encoder

# Pinecone rejects sparse vectors with more non-zero values than this.
MAX_SPARSE_VALUES = 1000


def _cap(vector: dict) -> dict:
    if len(vector["indices"]) <= MAX_SPARSE_VALUES:
        return vector
    top = sorted(zip(vector["values"], vector["indices"]), reverse=True)[:MAX_SPARSE_VALUES]
    return {"indices": [i for _, i in top], "values": [v for v, _ in top]}


class SparseEncoder:
    def __init__(self, encoder: BM25Encoder):
        self._encoder = encoder

    @classmethod
    def fit(cls, texts: list[str]) -> "SparseEncoder":
        encoder = BM25Encoder()
        encoder.fit(texts)
        return cls(encoder)

    @classmethod
    def load(cls, path: Path) -> "SparseEncoder":
        if not path.exists():
            raise FileNotFoundError(f"BM25 parameters not found at {path}; run: python -m scripts.fit_sparse")
        encoder = BM25Encoder()
        encoder.load(str(path))
        return cls(encoder)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._encoder.dump(str(path))

    def encode_documents(self, texts: list[str]) -> list[dict]:
        return [_cap(v) for v in self._encoder.encode_documents(texts)]

    def encode_query(self, text: str) -> dict:
        return _cap(self._encoder.encode_queries(text))

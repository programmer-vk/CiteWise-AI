from langchain_openai import OpenAIEmbeddings

from config.settings import Settings, get_settings


class DenseEmbedder:
    """OpenAI embeddings reduced to `embedding_dimensions` (Matryoshka truncation done by the API)."""

    def __init__(self, settings: Settings | None = None):
        settings = settings or get_settings()
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.dimensions = settings.embedding_dimensions
        self._model = OpenAIEmbeddings(
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            api_key=settings.openai_api_key,
            chunk_size=settings.embedding_batch_size,
            max_retries=6,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.embed_documents(texts)
        if len(vectors) != len(texts) or any(len(v) != self.dimensions for v in vectors):
            raise RuntimeError(f"OpenAI returned unexpected embeddings (expected {len(texts)} x {self.dimensions})")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._model.embed_query(text)

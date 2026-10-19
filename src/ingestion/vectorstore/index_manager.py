from pinecone import Pinecone, ServerlessSpec

from config.settings import Settings, get_settings
from src.common.logger import get_logger

log = get_logger(__name__)


def get_client(settings: Settings | None = None) -> Pinecone:
    settings = settings or get_settings()
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is not set")
    return Pinecone(api_key=settings.pinecone_api_key.get_secret_value())


def ensure_index(settings: Settings | None = None, pc: Pinecone | None = None):
    """Create the hybrid index if missing (blocks until ready); verify it if it exists. Returns an Index handle."""
    settings = settings or get_settings()
    pc = pc or get_client(settings)
    name = settings.pinecone_index_name

    if not pc.has_index(name):
        log.info("Creating Pinecone index '%s' (%dD, %s, %s/%s)", name, settings.embedding_dimensions,
                 settings.pinecone_metric, settings.pinecone_cloud, settings.pinecone_region)
        pc.create_index(
            name=name,
            dimension=settings.embedding_dimensions,
            metric=settings.pinecone_metric,
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
            tags={"project": "rag-system"},
        )
    else:
        desc = pc.describe_index(name)
        if desc.dimension != settings.embedding_dimensions or desc.metric != settings.pinecone_metric:
            raise RuntimeError(
                f"Index '{name}' exists with dimension={desc.dimension}, metric={desc.metric}; "
                f"expected {settings.embedding_dimensions}/{settings.pinecone_metric}. "
                "Use a different PINECONE_INDEX_NAME or delete the index."
            )
    return pc.Index(name)


def index_stats(settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    pc = get_client(settings)
    if not pc.has_index(settings.pinecone_index_name):
        return {"exists": False}
    stats = pc.Index(settings.pinecone_index_name).describe_index_stats()
    return {
        "exists": True,
        "total_vectors": stats.total_vector_count,
        "dimension": stats.dimension,
        "namespaces": {ns: summary.vector_count for ns, summary in (stats.namespaces or {}).items()},
    }

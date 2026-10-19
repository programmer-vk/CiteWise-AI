import json
from collections.abc import Iterator

from src.common.utils import api_retry
from src.ingestion.models import Chunk

# Pinecone caps an upsert request at 2 MB; stay under it with margin for encoding overhead.
MAX_REQUEST_BYTES = 1_500_000
MAX_DELETE_IDS = 1000


def build_records(chunks: list[Chunk], dense: list[list[float]], sparse: list[dict]) -> list[dict]:
    records = []
    for chunk, values, sparse_values in zip(chunks, dense, sparse, strict=True):
        record = {"id": chunk.id, "values": values, "metadata": chunk.metadata}
        if sparse_values["indices"]:
            record["sparse_values"] = sparse_values
        records.append(record)
    return records


def _batches(records: list[dict], max_count: int) -> Iterator[list[dict]]:
    batch, size = [], 0
    for record in records:
        record_size = len(json.dumps(record))
        if batch and (len(batch) >= max_count or size + record_size > MAX_REQUEST_BYTES):
            yield batch
            batch, size = [], 0
        batch.append(record)
        size += record_size
    if batch:
        yield batch


@api_retry()
def _upsert(index, batch: list[dict], namespace: str) -> int:
    return index.upsert(vectors=batch, namespace=namespace).upserted_count


def upsert_records(index, records: list[dict], namespace: str, max_batch: int) -> int:
    return sum(_upsert(index, batch, namespace) for batch in _batches(records, max_batch))


@api_retry()
def _delete(index, ids: list[str], namespace: str) -> None:
    index.delete(ids=ids, namespace=namespace)


def delete_ids(index, ids: list[str], namespace: str) -> int:
    for start in range(0, len(ids), MAX_DELETE_IDS):
        _delete(index, ids[start:start + MAX_DELETE_IDS], namespace)
    return len(ids)

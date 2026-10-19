from src.ingestion.embeddings.sparse import MAX_SPARSE_VALUES, _cap
from src.ingestion.manifest import Manifest
from src.ingestion.metadata import sanitize
from src.ingestion.models import Chunk, SourceFile
from src.ingestion.vectorstore import upserter
from src.ingestion.vectorstore.upserter import _batches, build_records


def _source(hash_char: str = "a") -> SourceFile:
    return SourceFile(path="p", rel_path="ZX Bank/a.pdf", category="banking", file_hash=hash_char * 64)


def test_manifest_tracks_current_state(sqlite_engine):
    manifest = Manifest(sqlite_engine)
    source = _source()
    assert not manifest.is_current(source)
    manifest.mark_done(source, ["banking:x:0000", "banking:x:0001"], 900, ["w"])
    assert manifest.is_current(source)
    assert not manifest.is_current(_source("b")), "a changed file hash must be re-ingested"
    manifest.mark_failed(_source("b"), "boom", keep_chunk_ids=["banking:x:0000"])
    record = manifest.get(source.rel_path)
    assert record.status == "failed" and record.chunk_ids == ["banking:x:0000"]
    assert manifest.summary()[0]["files"] == 1


def test_sanitize_drops_empty_and_coerces():
    assert sanitize({"a": None, "b": "", "c": [], "d": [1, None, "x"], "e": 3, "f": {"k": 1}}) == {
        "d": ["1", "x"], "e": 3, "f": "{'k': 1}"}


def test_sparse_cap_keeps_largest_values():
    vector = {"indices": list(range(MAX_SPARSE_VALUES + 5)), "values": [float(i) for i in range(MAX_SPARSE_VALUES + 5)]}
    capped = _cap(vector)
    assert len(capped["indices"]) == MAX_SPARSE_VALUES
    assert min(capped["values"]) == 5.0


def test_records_omit_empty_sparse_and_batches_respect_size(monkeypatch):
    chunks = [Chunk(id=f"c{i}", text="t", embed_text="t", metadata={"text": "x" * 2000}, token_count=1) for i in range(10)]
    records = build_records(chunks, [[0.1] * 768] * 10, [{"indices": [], "values": []}] * 10)
    assert "sparse_values" not in records[0]
    assert sum(len(b) for b in _batches(records, max_count=4)) == 10
    assert max(len(b) for b in _batches(records, max_count=4)) == 4
    monkeypatch.setattr(upserter, "MAX_REQUEST_BYTES", 30_000)
    assert max(len(b) for b in _batches(records, max_count=100)) < 10

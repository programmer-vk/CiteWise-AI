"""File-level operations used by the Streamlit ingestion tab."""

import hashlib
import tempfile
from pathlib import Path, PurePath

from config.categories import Category
from config.settings import Settings, get_settings
from src.ingestion.manifest import Manifest
from src.ingestion.models import PreparedFile, SourceFile
from src.ingestion.prepare import prepare_file
from src.ingestion.vectorstore.index_manager import get_client
from src.ingestion.vectorstore.upserter import delete_ids


def safe_filename(name: str) -> str:
    """Strip any directory parts a browser might send; refuse names that are empty or hidden."""
    name = PurePath(name.replace("\\", "/")).name.strip()
    if not name or name.startswith("."):
        raise ValueError(f"Invalid file name: {name!r}")
    return name


def save_upload(category: Category, filename: str, data: bytes, settings: Settings | None = None) -> Path:
    """Write an uploaded file into the category's first folder under DATA_DIR."""
    settings = settings or get_settings()
    folder = settings.data_dir / category.folders[0]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / safe_filename(filename)
    path.write_bytes(data)
    return path


def preview_upload(category: Category, filename: str, data: bytes) -> PreparedFile:
    """Load and chunk an uploaded file without saving it to DATA_DIR or calling any API."""
    name = safe_filename(filename)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(data)
        source = SourceFile(
            path=str(path),
            rel_path=f"{category.folders[0]}/{name}",
            category=category.slug,
            file_hash=hashlib.sha256(data).hexdigest(),
            loader=category.loader,
        )
        return prepare_file(source)


def delete_ingested_file(rel_path: str, remove_from_disk: bool = False, settings: Settings | None = None) -> int:
    """Remove a file's vectors from Pinecone and its manifest entry. Returns the number of vectors deleted."""
    settings = settings or get_settings()
    manifest = Manifest()
    record = manifest.get(rel_path)
    deleted = 0
    if record and record.chunk_ids:
        index = get_client(settings).Index(settings.pinecone_index_name)
        deleted = delete_ids(index, record.chunk_ids, settings.pinecone_namespace)
    manifest.delete(rel_path)
    if remove_from_disk:
        path = (settings.data_dir / rel_path).resolve()
        if settings.data_dir.resolve() in path.parents and path.is_file():
            path.unlink()
    return deleted

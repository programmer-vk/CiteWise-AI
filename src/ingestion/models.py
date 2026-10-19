from dataclasses import dataclass, field
from pathlib import PurePosixPath

from src.common.utils import file_id_from_hash


@dataclass(frozen=True)
class SourceFile:
    """A file under DATA_DIR, resolved to its category."""

    path: str          # absolute path (str so it pickles cheaply across processes)
    rel_path: str      # POSIX path relative to DATA_DIR, e.g. "ZX Bank/About ZX Bank Ltd.pdf"
    category: str
    file_hash: str
    loader: str | None = None  # category-level loader override, e.g. "resume"

    @property
    def file_id(self) -> str:
        return file_id_from_hash(self.file_hash)

    @property
    def file_type(self) -> str:
        return PurePosixPath(self.rel_path).suffix.lower().lstrip(".")

    @property
    def file_name(self) -> str:
        return PurePosixPath(self.rel_path).name

    @property
    def stem(self) -> str:
        return PurePosixPath(self.rel_path).stem

    @property
    def source_folder(self) -> str:
        return PurePosixPath(self.rel_path).parts[0]

    @property
    def subfolder(self) -> str | None:
        parts = PurePosixPath(self.rel_path).parts[1:-1]
        return "/".join(parts) or None


@dataclass
class Part:
    """One structural unit produced by a loader: a page, a slide, a resume section or a whole document."""

    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class LoadedFile:
    source: SourceFile
    doc_title: str
    parts: list[Part]
    extra_metadata: dict = field(default_factory=dict)  # file-level metadata copied onto every chunk
    warnings: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    id: str
    text: str          # clean chunk text, stored in Pinecone metadata
    embed_text: str    # context header + text, used for dense and sparse embeddings
    metadata: dict
    token_count: int   # tokens of embed_text


@dataclass
class PreparedFile:
    source: SourceFile
    chunks: list[Chunk] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def token_count(self) -> int:
        return sum(c.token_count for c in self.chunks)

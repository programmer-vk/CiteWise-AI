from collections.abc import Callable

from src.ingestion.loaders import docx_loader, html_loader, markdown_loader, pdf_loader, pptx_loader, resume_loader
from src.ingestion.models import LoadedFile, SourceFile

Loader = Callable[[SourceFile], LoadedFile]

BY_NAME: dict[str, Loader] = {
    "pdf": pdf_loader.load,
    "resume": resume_loader.load,
    "html": html_loader.load,
    "docx": docx_loader.load,
    "pptx": pptx_loader.load,
    "markdown": markdown_loader.load,
}

BY_EXTENSION: dict[str, str] = {
    "pdf": "pdf",
    "html": "html",
    "htm": "html",
    "docx": "docx",
    "pptx": "pptx",
    "md": "markdown",
}


def loader_name(source: SourceFile) -> str:
    if source.loader:
        if source.loader not in BY_NAME:
            raise ValueError(f"Unknown loader '{source.loader}' configured for category '{source.category}'")
        return source.loader
    try:
        return BY_EXTENSION[source.file_type]
    except KeyError:
        raise ValueError(f"No loader for .{source.file_type} files") from None


def load_file(source: SourceFile) -> LoadedFile:
    return BY_NAME[loader_name(source)](source)

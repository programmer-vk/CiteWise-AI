"""Verify the environment before running ingestion.

    python -m scripts.check_setup            # local checks only
    python -m scripts.check_setup --online   # also calls OpenAI, Pinecone and LangSmith
"""

import argparse
import importlib
import shutil
import sys
from collections import Counter, defaultdict

from config import get_categories, get_settings

REQUIRED_MODULES = [
    "langchain", "langchain_openai", "langchain_pinecone", "langchain_text_splitters", "langsmith",
    "openai", "pinecone", "pinecone_text", "pymupdf", "pymupdf4llm", "pytesseract", "bs4",
    "markdownify", "mammoth", "docx", "pptx", "tiktoken", "yaml", "tenacity", "streamlit",
    "psycopg", "psycopg_pool", "sqlalchemy", "alembic", "langgraph.checkpoint.postgres",
]

results: list[tuple[str, str, str]] = []


def report(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    print(f"[{status:4}] {name}{' - ' + detail if detail else ''}")


def mask(secret) -> str:
    value = secret.get_secret_value() if secret else ""
    return f"set ({value[:4]}...{value[-4:]})" if len(value) > 8 else ("set" if value else "")


def check_python() -> None:
    ok = sys.version_info >= (3, 11)
    report("OK" if ok else "FAIL", "Python version", sys.version.split()[0])


def check_packages() -> None:
    missing = []
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - report any import failure
            missing.append(f"{module} ({type(exc).__name__})")
    if missing:
        report("FAIL", "Python packages", "missing: " + ", ".join(missing))
    else:
        report("OK", "Python packages", f"{len(REQUIRED_MODULES)} modules import")


def check_env() -> None:
    settings = get_settings()
    env_file = settings.model_config["env_file"]
    report("OK" if env_file.exists() else "WARN", ".env file", str(env_file) if env_file.exists() else "not found; copy .env.example to .env")
    for name in ("openai_api_key", "pinecone_api_key", "langsmith_api_key"):
        shown = mask(getattr(settings, name))
        status = "OK" if shown else ("WARN" if name == "langsmith_api_key" else "FAIL")
        report(status, name.upper(), shown or "empty")
    report("OK", "Embedding config", f"{settings.embedding_model} @ {settings.embedding_dimensions}D, sparse={settings.sparse_encoder}")
    report("OK", "Chunking config", f"{settings.chunk_size_tokens} tokens, overlap {settings.chunk_overlap_tokens}")


def check_data() -> None:
    settings, registry = get_settings(), get_categories()
    data_dir = settings.data_dir
    if not data_dir.is_dir():
        report("FAIL", "Data directory", f"{data_dir} does not exist")
        return
    report("OK", "Data directory", str(data_dir))

    counts: dict[str, Counter] = defaultdict(Counter)
    unsupported: Counter = Counter()
    unmapped = []
    for folder in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        category = registry.category_for_folder(folder.name)
        if category is None:
            unmapped.append(folder.name)
            continue
        for path in folder.rglob("*"):
            if not path.is_file() or registry.is_ignored(path):
                continue
            if registry.is_supported(path):
                counts[category.slug][path.suffix.lower()] += 1
            else:
                unsupported[path.suffix.lower() or "<none>"] += 1

    for slug in registry.categories:
        files = counts.get(slug)
        if files:
            detail = ", ".join(f"{n} {ext}" for ext, n in files.most_common())
            report("OK", f"Category '{slug}'", detail)
        else:
            report("WARN", f"Category '{slug}'", "no supported files found")
    if unmapped:
        report("WARN", "Unmapped folders", ", ".join(unmapped) + " (add them to config/categories.yaml)")
    if unsupported:
        report("WARN", "Unsupported files", ", ".join(f"{n} {ext}" for ext, n in unsupported.items()))


def check_tesseract() -> None:
    settings = get_settings()
    if not settings.ocr_enabled:
        report("OK", "OCR", "disabled")
        return
    import pytesseract

    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = str(settings.tesseract_cmd)
    elif not shutil.which("tesseract"):
        report("WARN", "Tesseract OCR", "not found; scanned PDF pages will be skipped until it is installed")
        return
    try:
        report("OK", "Tesseract OCR", f"version {pytesseract.get_tesseract_version()}")
    except Exception as exc:  # noqa: BLE001
        report("WARN", "Tesseract OCR", f"not usable ({exc}); scanned PDF pages will be skipped")


def check_database() -> None:
    settings = get_settings()
    if not settings.database_url:
        report("FAIL", "Database", "DATABASE_URL is not set (see .env.example)")
        return
    try:
        from alembic.config import Config
        from alembic.script import ScriptDirectory
        from sqlalchemy import text

        from config import PROJECT_ROOT
        from src.db.engine import get_engine

        engine = get_engine()
        with engine.connect() as conn:
            version = conn.execute(text("SHOW server_version")).scalar()
            current = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            counts = {t: conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
                      for t in ("categories", "ingested_files", "conversations")}
        head = ScriptDirectory.from_config(Config(str(PROJECT_ROOT / "alembic.ini"))).get_current_head()
        where = engine.url.render_as_string(hide_password=True)
        report("OK", "Database", f"PostgreSQL {version} at {where}")
        report("OK" if current == head else "FAIL", "Schema", f"revision {current}" +
               ("" if current == head else f" (latest is {head}; run: alembic upgrade head)"))
        status = "OK" if counts["categories"] else "WARN"
        report(status, "Database rows", ", ".join(f"{n:,} {t}" for t, n in counts.items()) +
               ("" if counts["categories"] else " (run: python -m scripts.migrate_to_postgres)"))
    except Exception as exc:  # noqa: BLE001
        report("FAIL", "Database", f"{type(exc).__name__}: {str(exc)[:200]}")


def check_artifacts() -> None:
    path = get_settings().artifacts_dir
    path.mkdir(parents=True, exist_ok=True)
    probe = path / ".write_test"
    try:
        probe.write_text("ok")
        probe.unlink()
        report("OK", "Artifacts directory", str(path))
    except OSError as exc:
        report("FAIL", "Artifacts directory", f"not writable: {exc}")


def check_online() -> None:
    settings = get_settings()

    try:
        from langchain_openai import OpenAIEmbeddings

        embedder = OpenAIEmbeddings(
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            api_key=settings.openai_api_key,
        )
        size = len(embedder.embed_query("connection check"))
        status = "OK" if size == settings.embedding_dimensions else "FAIL"
        report(status, "OpenAI embeddings", f"returned {size}D vector")
    except Exception as exc:  # noqa: BLE001
        report("FAIL", "OpenAI embeddings", str(exc)[:200])

    try:
        from pinecone import Pinecone

        pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value() if settings.pinecone_api_key else None)
        names = pc.list_indexes().names()
        if settings.pinecone_index_name in names:
            desc = pc.describe_index(settings.pinecone_index_name)
            ok = desc.dimension == settings.embedding_dimensions and desc.metric == settings.pinecone_metric
            report("OK" if ok else "FAIL", "Pinecone index",
                   f"'{settings.pinecone_index_name}' exists (dim={desc.dimension}, metric={desc.metric})")
        else:
            report("OK", "Pinecone", f"connected; index '{settings.pinecone_index_name}' not created yet ({len(names)} indexes exist)")
    except Exception as exc:  # noqa: BLE001
        report("FAIL", "Pinecone", str(exc)[:200])

    if settings.langsmith_api_key:
        try:
            from langsmith import Client

            client = Client(api_key=settings.langsmith_api_key.get_secret_value(), api_url=settings.langsmith_endpoint)
            next(iter(client.list_projects(limit=1)), None)
            report("OK", "LangSmith", f"connected; project '{settings.langsmith_project}'")
        except Exception as exc:  # noqa: BLE001
            report("FAIL", "LangSmith", str(exc)[:200])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--online", action="store_true", help="also test API connections")
    args = parser.parse_args()

    check_python()
    check_packages()
    check_env()
    check_database()
    check_data()
    check_tesseract()
    check_artifacts()
    if args.online:
        check_online()

    failures = sum(1 for status, *_ in results if status == "FAIL")
    warnings = sum(1 for status, *_ in results if status == "WARN")
    print(f"\n{failures} failure(s), {warnings} warning(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

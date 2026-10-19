from pathlib import Path

import pytest

from config import PROJECT_ROOT, Settings, add_category, load_categories, load_categories_from_db, seed_categories
from src.common.utils import count_tokens, file_id_from_hash, sha256_file, slugify


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.embedding_dimensions == 768
    assert settings.pinecone_metric == "dotproduct"
    assert settings.data_dir.is_absolute()
    assert settings.artifacts_dir == PROJECT_ROOT / "artifacts"


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        Settings(_env_file=None, chunk_size_tokens=100, chunk_overlap_tokens=100)


def test_categories_file_loads(seed_registry):
    registry = seed_registry
    assert {"cv", "banking", "automotive", "education", "aviation", "technical"} <= set(registry.categories)
    assert registry.category_for_folder("CloudWay-24").slug == "aviation"
    assert registry.category_for_folder("resumes").loader == "resume"
    assert registry.is_supported(Path("a.PDF"))
    assert not registry.is_supported(Path("a.doc"))
    assert registry.is_ignored(Path(".DS_Store"))
    assert registry.is_ignored(Path("~$draft.docx"))


def test_category_for_path(tmp_path, seed_registry):
    registry = seed_registry
    file_path = tmp_path / "ZX Bank" / "sub" / "policy.pdf"
    assert registry.category_for_path(file_path, tmp_path).slug == "banking"
    assert registry.category_for_path(tmp_path / "loose.pdf", tmp_path) is None
    assert registry.category_for_path(Path("/elsewhere/ZX Bank/x.pdf"), tmp_path) is None


def test_duplicate_folder_mapping_rejected(tmp_path):
    cfg = tmp_path / "categories.yaml"
    cfg.write_text("categories:\n  a: {folders: [X]}\n  b: {folders: [x]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapped to both"):
        load_categories(cfg)


def test_every_data_folder_is_mapped(seed_registry):
    data_dir = Settings(_env_file=None).data_dir
    if not data_dir.is_dir():
        pytest.skip("data directory not present")
    registry = seed_registry
    unmapped = [p.name for p in data_dir.iterdir() if p.is_dir() and registry.category_for_folder(p.name) is None]
    assert unmapped == []


def test_database_registry_matches_seed(sqlite_engine, seed_registry):
    assert set(seed_categories(sqlite_engine)) == set(seed_registry.categories)
    assert seed_categories(sqlite_engine) == [], "seeding twice adds nothing"
    from_db = load_categories_from_db(sqlite_engine)
    assert from_db.categories == seed_registry.categories
    assert from_db.supported_extensions == seed_registry.supported_extensions


def test_add_category_validates_and_persists(sqlite_engine):
    seed_categories(sqlite_engine)
    created = add_category("mechanical", "Mechanical Docs", "Mechanical engineering manuals", engine=sqlite_engine)
    assert created.folders == ("Mechanical Docs",)
    assert "mechanical" in load_categories_from_db(sqlite_engine).categories
    for slug, folder in [("mechanical", "Other"), ("x2", "resumes"), ("Bad Slug", "B"), ("ok", "bad/folder")]:
        with pytest.raises(ValueError):
            add_category(slug, folder, engine=sqlite_engine)


def test_utils(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"hello")
    digest = sha256_file(f)
    assert digest == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    assert file_id_from_hash(digest) == digest[:16]
    assert count_tokens("hello world") == 2
    assert slugify("ZX Bank!") == "zx-bank"
    assert slugify("***") == "uncategorized"

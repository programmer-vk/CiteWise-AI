import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from config.settings import get_settings


@dataclass(frozen=True)
class Category:
    slug: str
    folders: tuple[str, ...]
    description: str = ""
    loader: str | None = None
    chunk_size_tokens: int | None = None
    chunk_overlap_tokens: int | None = None


@dataclass(frozen=True)
class CategoryRegistry:
    categories: dict[str, Category]
    supported_extensions: frozenset[str]
    ignore_names: frozenset[str] = field(default_factory=frozenset)
    ignore_prefixes: tuple[str, ...] = ()

    @property
    def folder_to_slug(self) -> dict[str, str]:
        return {
            folder.casefold(): cat.slug
            for cat in self.categories.values()
            for folder in cat.folders
        }

    def get(self, slug: str) -> Category:
        return self.categories[slug]

    def category_for_folder(self, folder_name: str) -> Category | None:
        slug = self.folder_to_slug.get(folder_name.casefold())
        return self.categories[slug] if slug else None

    def category_for_path(self, file_path: Path, data_dir: Path) -> Category | None:
        """Category of a file, from the first folder below data_dir."""
        try:
            relative = file_path.resolve().relative_to(data_dir.resolve())
        except ValueError:
            return None
        if len(relative.parts) < 2:
            return None
        return self.category_for_folder(relative.parts[0])

    def is_ignored(self, file_path: Path) -> bool:
        name = file_path.name
        return name in self.ignore_names or name.startswith(self.ignore_prefixes)

    def is_supported(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self.supported_extensions


def _check_folders(categories: list[Category]) -> None:
    seen: dict[str, str] = {}
    for category in categories:
        if not category.folders:
            raise ValueError(f"Category '{category.slug}' has no folders")
        for folder in category.folders:
            key = folder.casefold()
            if key in seen:
                raise ValueError(f"Folder '{folder}' is mapped to both '{seen[key]}' and '{category.slug}'")
            seen[key] = category.slug


def _registry(categories: list[Category], raw: dict) -> CategoryRegistry:
    _check_folders(categories)
    return CategoryRegistry(
        categories={c.slug: c for c in categories},
        supported_extensions=frozenset(ext.lower() for ext in raw.get("supported_extensions", [])),
        ignore_names=frozenset(raw.get("ignore_names", [])),
        ignore_prefixes=tuple(raw.get("ignore_prefixes", [])),
    )


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_categories(path: Path) -> CategoryRegistry:
    """Categories and file rules from a YAML file (the seed for the database, and for tests)."""
    raw = _read_yaml(path)
    categories = [
        Category(
            slug=slug,
            folders=tuple((spec or {}).get("folders") or []),
            description=(spec or {}).get("description", ""),
            loader=(spec or {}).get("loader"),
            chunk_size_tokens=(spec or {}).get("chunk_size_tokens"),
            chunk_overlap_tokens=(spec or {}).get("chunk_overlap_tokens"),
        )
        for slug, spec in (raw.get("categories") or {}).items()
    ]
    return _registry(categories, raw)


def load_categories_from_db(engine=None, rules_path: Path | None = None) -> CategoryRegistry:
    """Categories from the `categories` table; file rules (extensions, ignores) from the YAML."""
    from sqlalchemy import select

    from src.db.engine import session_scope
    from src.db.models import CategoryRow

    with session_scope(engine) as s:
        rows = s.scalars(select(CategoryRow).order_by(CategoryRow.created_at, CategoryRow.slug)).all()
        return registry_from_rows(rows, rules_path)


def category_from_row(row) -> Category:
    return Category(slug=row.slug, folders=tuple(row.folders or []), description=row.description or "",
                    loader=row.loader, chunk_size_tokens=row.chunk_size_tokens,
                    chunk_overlap_tokens=row.chunk_overlap_tokens)


def registry_from_rows(rows, rules_path: Path | None = None) -> CategoryRegistry:
    """A registry from `categories` table rows (sync or async session); file rules from the YAML."""
    return _registry([category_from_row(r) for r in rows], _read_yaml(rules_path or get_settings().categories_file))


@lru_cache
def get_categories() -> CategoryRegistry:
    """The live category registry (database). Cached per process; add_category refreshes it."""
    return load_categories_from_db()


_SLUG = re.compile(r"^[a-z][a-z0-9_-]{1,39}$")
_BAD_FOLDER_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def validate_new_category(slug: str, folder: str, registry: CategoryRegistry) -> tuple[str, str]:
    slug, folder = slug.strip(), folder.strip()
    if not _SLUG.match(slug):
        raise ValueError("Slug must be 2-40 characters: lowercase letters, digits, '-' or '_', starting with a letter")
    if not folder or folder in {".", ".."} or _BAD_FOLDER_CHARS.search(folder):
        raise ValueError("Folder name is empty or contains characters not allowed in folder names")
    if slug in registry.categories:
        raise ValueError(f"Category '{slug}' already exists")
    owner = registry.category_for_folder(folder)
    if owner:
        raise ValueError(f"Folder '{folder}' already belongs to '{owner.slug}'")
    return slug, folder


def validate_folders(slug: str, folders: list[str], registry: CategoryRegistry) -> list[str]:
    """Folder names for category `slug`: valid names, none already used by another category."""
    cleaned = list(dict.fromkeys(f.strip() for f in folders))
    if not cleaned:
        raise ValueError("A category needs at least one folder")
    for folder in cleaned:
        if not folder or folder in {".", ".."} or _BAD_FOLDER_CHARS.search(folder):
            raise ValueError(f"Folder name '{folder}' is empty or contains characters not allowed in folder names")
        owner = registry.category_for_folder(folder)
        if owner and owner.slug != slug:
            raise ValueError(f"Folder '{folder}' already belongs to '{owner.slug}'")
    return cleaned


def validate_chunking(size: int | None, overlap: int | None, default_size: int) -> None:
    if overlap is not None and overlap >= (size or default_size):
        raise ValueError("chunk_overlap_tokens must be smaller than the chunk size")


def add_category(slug: str, folder: str, description: str = "", engine=None) -> Category:
    """Create a category in the database and refresh the cached registry."""
    from src.db.engine import session_scope
    from src.db.models import CategoryRow

    slug, folder = validate_new_category(slug, folder, load_categories_from_db(engine))
    with session_scope(engine) as s:
        s.add(CategoryRow(slug=slug, description=description.strip(), folders=[folder]))
    get_categories.cache_clear()
    return load_categories_from_db(engine).get(slug)


def seed_categories(engine=None, path: Path | None = None) -> list[str]:
    """Insert categories from the YAML that the database doesn't have yet. Returns the slugs added."""
    from src.db.engine import session_scope
    from src.db.models import CategoryRow

    seed = load_categories(path or get_settings().categories_file)
    with session_scope(engine) as s:
        existing = {slug for (slug,) in s.query(CategoryRow.slug)}
        added = []
        for category in seed.categories.values():
            if category.slug in existing:
                continue
            s.add(CategoryRow(slug=category.slug, description=category.description, folders=list(category.folders),
                              loader=category.loader, chunk_size_tokens=category.chunk_size_tokens,
                              chunk_overlap_tokens=category.chunk_overlap_tokens))
            added.append(category.slug)
    get_categories.cache_clear()
    return added

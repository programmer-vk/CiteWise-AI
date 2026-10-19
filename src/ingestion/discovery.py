from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from config.categories import CategoryRegistry
from src.common.utils import sha256_file
from src.ingestion.models import SourceFile


@dataclass
class DiscoveryResult:
    files: list[SourceFile] = field(default_factory=list)
    unmapped: list[str] = field(default_factory=list)      # paths outside any mapped category folder
    unsupported: list[str] = field(default_factory=list)   # mapped, but extension not supported


def _iter_candidates(data_dir: Path, paths: Iterable[Path] | None) -> Iterable[Path]:
    roots = [data_dir] if not paths else [Path(p) for p in paths]
    for root in roots:
        root = root if root.is_absolute() else (data_dir / root)
        if root.is_file():
            yield root
        elif root.is_dir():
            yield from (p for p in root.rglob("*") if p.is_file())


def discover(
    data_dir: Path,
    registry: CategoryRegistry,
    categories: Iterable[str] | None = None,
    paths: Iterable[Path] | None = None,
    limit_per_category: int | None = None,
) -> DiscoveryResult:
    """Find ingestible files. `paths` may be files or folders, absolute or relative to data_dir."""
    wanted = set(categories) if categories else None
    unknown = (wanted or set()) - set(registry.categories)
    if unknown:
        raise ValueError(f"Unknown categories: {', '.join(sorted(unknown))}")

    data_dir = data_dir.resolve()
    result = DiscoveryResult()
    per_category: dict[str, int] = {}
    seen: set[Path] = set()

    for path in sorted(_iter_candidates(data_dir, paths)):
        path = path.resolve()
        if path in seen or registry.is_ignored(path):
            continue
        seen.add(path)

        category = registry.category_for_path(path, data_dir)
        if category is None:
            result.unmapped.append(str(path))
            continue
        if wanted and category.slug not in wanted:
            continue
        if not registry.is_supported(path):
            result.unsupported.append(str(path))
            continue
        if limit_per_category and per_category.get(category.slug, 0) >= limit_per_category:
            continue
        per_category[category.slug] = per_category.get(category.slug, 0) + 1

        result.files.append(
            SourceFile(
                path=str(path),
                rel_path=path.relative_to(data_dir).as_posix(),
                category=category.slug,
                file_hash=sha256_file(path),
                loader=category.loader,
            )
        )
    return result

"""The seeded roles: admin plus one specialist role per category (run by scripts/seed_roles.py)."""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.auth.permissions import ALL_PERMISSIONS, SPECIALIST_PERMISSIONS
from src.db.models import CategoryRow, Role, RoleCategory, RolePermission

ADMIN_ROLE = "admin"

# Category slug -> specialist role. Roles for future categories (e.g. mechanical) are created
# by an admin once the category exists.
SPECIALISTS = {
    "cv": ("hr_specialist", "HR specialist: candidate resumes"),
    "technical": ("technical_specialist", "Technical specialist: Velvera Technologies documentation"),
    "banking": ("banking_specialist", "Banking specialist: ZX Bank documents"),
    "aviation": ("aviation_specialist", "Aviation specialist: CloudWay-24 documents"),
    "automotive": ("automotive_specialist", "Automotive specialist: Aventro Motors content"),
    "education": ("education_specialist", "Education specialist: Cendara University documents"),
}


@dataclass
class SeedResult:
    created: list[str]
    skipped: list[str]


def seed_roles(session: Session) -> SeedResult:
    """Create missing seeded roles. Existing roles are never changed (admins may have edited them)."""
    existing = set(session.scalars(select(Role.name)))
    categories = set(session.scalars(select(CategoryRow.slug)))
    result = SeedResult(created=[], skipped=[])

    if ADMIN_ROLE not in existing:
        session.add(Role(name=ADMIN_ROLE, description="Full access to every category and all administration",
                         is_system=True, requestable=False, all_categories=True,
                         permissions=[RolePermission(permission=str(p)) for p in sorted(ALL_PERMISSIONS)]))
        result.created.append(ADMIN_ROLE)

    for slug, (name, description) in SPECIALISTS.items():
        if name in existing:
            continue
        if slug not in categories:
            result.skipped.append(f"{name} (category '{slug}' doesn't exist)")
            continue
        session.add(Role(name=name, description=description, is_system=False, requestable=True,
                         permissions=[RolePermission(permission=str(p)) for p in sorted(SPECIALIST_PERMISSIONS)],
                         categories=[RoleCategory(category_slug=slug)]))
        result.created.append(name)
    session.flush()
    return result

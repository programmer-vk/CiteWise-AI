"""What a signed-in user may do: the union of their roles' permissions and categories.

Built from the database on every request, so approvals and revocations apply immediately.
"""

from dataclasses import dataclass
from enum import StrEnum

from src.auth.permissions import Permission


class UserStatus(StrEnum):
    PENDING = "pending"
    ACTIVE = "active"
    REJECTED = "rejected"
    DISABLED = "disabled"


@dataclass(frozen=True)
class AccessContext:
    user_id: int
    username: str
    status: str
    roles: tuple[str, ...]
    permissions: frozenset[str]
    all_categories: bool
    categories: frozenset[str]          # ignored when all_categories is True
    via_api_key: bool = False

    @property
    def is_active(self) -> bool:
        return self.status == UserStatus.ACTIVE

    def can(self, permission: Permission | str) -> bool:
        return self.is_active and str(permission) in self.permissions

    def can_access_category(self, slug: str) -> bool:
        return self.is_active and (self.all_categories or slug in self.categories)

    def covers(self, permissions: set[str], all_categories: bool, categories: set[str]) -> bool:
        """Whether this caller holds at least the given access (so may grant or manage it)."""
        if not set(permissions) <= self.permissions:
            return False
        if self.all_categories:
            return True
        return not all_categories and set(categories) <= self.categories

    def allowed_categories(self, known: list[str] | set[str]) -> list[str]:
        """The subset of `known` categories this user may read, in the given order."""
        if not self.is_active:
            return []
        return [c for c in known if self.all_categories or c in self.categories]


def access_from_user(user, api_key_categories: list[str] | None = None) -> AccessContext:
    """`user` is a db User with roles loaded. An API key may narrow categories, never widen them."""
    roles = list(user.roles)
    permissions = frozenset(p.permission for r in roles for p in r.permissions)
    all_categories = any(r.all_categories for r in roles)
    categories = frozenset(c.category_slug for r in roles for c in r.categories)
    if api_key_categories is not None:
        allowed = set(api_key_categories)
        categories = frozenset(allowed if all_categories else categories & allowed)
        all_categories = False
    return AccessContext(
        user_id=user.id, username=user.username, status=user.status, roles=tuple(r.name for r in roles),
        permissions=permissions, all_categories=all_categories, categories=categories,
        via_api_key=api_key_categories is not None,
    )

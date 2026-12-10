"""Create (or reset) a read-only demo account for showing the app to visitors.

    python -m scripts.create_demo_user --password-env DEMO_PASSWORD                   # Cloud Run job
    python -m scripts.create_demo_user --username guest --exclude cv,banking --password-env DEMO_PASSWORD

The account gets one role, `demo` by default: chat, search and viewing the Quality page (no uploads, no file
management, no administration, no starting evaluations), in every category except the excluded ones
(resumes by default). Running it again resets the password, unlocks the account, and brings the role's
categories and permissions up to date.
"""

import argparse
import os
import sys

from sqlalchemy import select

from config import get_settings
from src.auth.access import UserStatus
from src.auth.passwords import hash_password, password_problems
from src.auth.permissions import Permission
from src.auth.tokens import utcnow
from src.db.engine import session_scope
from src.db.models import AuditLog, CategoryRow, Role, RoleCategory, RolePermission, User, UserRole

DEMO_PERMISSIONS = (Permission.CHAT, Permission.SEARCH, Permission.VIEW_EVALUATION)  # view, never run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--username", default="demo")
    parser.add_argument("--email", default="demo@citewise.invalid")
    parser.add_argument("--role", default="demo")
    parser.add_argument("--exclude", default="cv", help="comma-separated category slugs left out (default: cv)")
    parser.add_argument("--password-env", metavar="VAR", required=True,
                        help="read the password from this environment variable")
    args = parser.parse_args()

    username, email = args.username.strip().lower(), args.email.strip().lower()
    password = os.environ.get(args.password_env, "")
    problems = password_problems(password, min_length=get_settings().password_min_length,
                                 username=username, email=email)
    if not password or problems:
        sys.exit(f"{args.password_env}: " + ("; ".join(problems) or "empty or not set"))
    excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}

    with session_scope() as s:
        categories = sorted(c for c in s.scalars(select(CategoryRow.slug)) if c not in excluded)
        if not categories:
            sys.exit("No categories left to grant; run scripts.seed_categories first or exclude fewer.")

        role = s.scalar(select(Role).where(Role.name == args.role))
        if role is None:
            role = Role(name=args.role, description="Demo visitors: chat and search, read-only",
                        is_system=False, requestable=False, all_categories=False)
            s.add(role)
        elif role.all_categories or {p.permission for p in role.permissions} - {str(p) for p in DEMO_PERMISSIONS}:
            sys.exit(f"Role '{args.role}' exists with wider access; choose another --role name.")
        role.permissions = [RolePermission(permission=str(p)) for p in DEMO_PERMISSIONS]
        role.categories = [RoleCategory(category_slug=c) for c in categories]
        s.flush()

        user = s.scalar(select(User).where(User.username == username))
        if user is None:
            if s.scalar(select(User.id).where(User.email == email)):
                sys.exit(f"Email {email} is already registered.")
            user = User(username=username, email=email, full_name="Demo visitor", password_hash="",
                        status=UserStatus.ACTIVE)
            s.add(user)
        elif s.scalar(select(UserRole.user_id).join(Role).where(UserRole.user_id == user.id, Role.name != args.role)):
            sys.exit(f"User '{username}' has other roles; refusing to turn it into a demo account.")
        user.password_hash = hash_password(password)
        user.password_changed_at = utcnow()
        user.status, user.failed_logins, user.locked_until = UserStatus.ACTIVE, 0, None
        s.flush()
        if not s.get(UserRole, (user.id, role.id)):
            s.add(UserRole(user_id=user.id, role_id=role.id))
        s.add(AuditLog(user_id=user.id, action="user.demo_account_by_cli", target=username,
                       details={"role": args.role, "categories": categories}))

    print(f"Demo account '{username}' is ready: chat and search in {', '.join(categories)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

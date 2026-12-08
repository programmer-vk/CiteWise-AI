"""Create an administrator account (or make an existing user an administrator).

    python -m scripts.create_admin --username admin --email admin@example.com
    python -m scripts.create_admin --username alice --promote          # existing user -> admin
    python -m scripts.create_admin --username admin --promote --reset-password   # locked out admin
    echo <password> | python -m scripts.create_admin --username ci --email ci@example.com --password-stdin
    python -m scripts.create_admin --username admin --email a@example.com --password-env ADMIN_PASSWORD   # Cloud Run job

The password is asked for interactively unless --password-stdin or --password-env is given. The first admin also
becomes the owner of conversations that have no owner yet (those migrated from SQLite).
"""

import argparse
import getpass
import os
import sys

from sqlalchemy import select, update

from config import get_settings
from src.auth.access import UserStatus
from src.auth.passwords import hash_password, password_problems
from src.auth.roles import ADMIN_ROLE, seed_roles
from src.auth.tokens import utcnow
from src.db.engine import session_scope
from src.db.models import AuditLog, ConversationRow, Role, User, UserRole


def read_password(args, username: str, email: str) -> str:
    settings = get_settings()
    if args.password_env:
        password = os.environ.get(args.password_env, "")
        if not password:
            sys.exit(f"Environment variable {args.password_env} is empty or not set.")
    elif args.password_stdin:
        # PowerShell can prepend a byte-order mark when piping text; it is never part of a password.
        password = sys.stdin.readline().lstrip("﻿").rstrip("\r\n")
    else:
        password = getpass.getpass("Password: ")
        if getpass.getpass("Repeat password: ") != password:
            sys.exit("Passwords don't match.")
    problems = password_problems(password, min_length=settings.password_min_length, username=username, email=email)
    if problems:
        sys.exit("Password " + "; ".join(problems))
    return password


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--username", required=True)
    parser.add_argument("--email")
    parser.add_argument("--full-name", default="")
    parser.add_argument("--promote", action="store_true", help="grant admin to an existing user instead of creating one")
    parser.add_argument("--reset-password", action="store_true", help="with --promote: also set a new password")
    password_source = parser.add_mutually_exclusive_group()
    password_source.add_argument("--password-stdin", action="store_true", help="read the password from standard input")
    password_source.add_argument("--password-env", metavar="VAR", help="read the password from this environment variable")
    args = parser.parse_args()
    username = args.username.strip().lower()

    with session_scope() as s:
        seed_roles(s)
        admin_role = s.scalar(select(Role).where(Role.name == ADMIN_ROLE))
        first_admin = not s.scalar(select(UserRole.user_id).where(UserRole.role_id == admin_role.id).limit(1))
        user = s.scalar(select(User).where(User.username == username))

        if args.promote:
            if user is None:
                sys.exit(f"No user '{username}'.")
            if args.reset_password:
                user.password_hash = hash_password(read_password(args, username, user.email))
                user.password_changed_at = utcnow()
                user.failed_logins, user.locked_until = 0, None
        else:
            if user is not None:
                sys.exit(f"User '{username}' already exists; use --promote to make them an administrator.")
            if not args.email:
                sys.exit("--email is required when creating a user.")
            email = args.email.strip().lower()
            if s.scalar(select(User.id).where(User.email == email)):
                sys.exit(f"Email {email} is already registered.")
            user = User(username=username, email=email, full_name=args.full_name,
                        password_hash=hash_password(read_password(args, username, email)),
                        status=UserStatus.ACTIVE, password_changed_at=utcnow())
            s.add(user)
            s.flush()

        user.status = UserStatus.ACTIVE
        if not s.get(UserRole, (user.id, admin_role.id)):
            s.add(UserRole(user_id=user.id, role_id=admin_role.id))
        claimed = 0
        if first_admin:
            claimed = s.execute(update(ConversationRow).where(ConversationRow.user_id.is_(None))
                                .values(user_id=user.id)).rowcount
        s.add(AuditLog(user_id=user.id, action="user.admin_granted_by_cli", target=user.username,
                       details={"promoted": args.promote, "claimed_conversations": claimed}))

    print(f"'{username}' is now an administrator.")
    if claimed:
        print(f"Assigned {claimed} existing conversation(s) to '{username}'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

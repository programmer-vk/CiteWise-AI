"""Create the default roles (admin + one specialist role per category). Safe to run again.

    python -m scripts.seed_roles
"""

import sys

from src.auth.roles import seed_roles
from src.db.engine import session_scope


def main() -> int:
    with session_scope() as s:
        result = seed_roles(s)
    print(f"Created: {', '.join(result.created) or '(none; all present)'}")
    for skipped in result.skipped:
        print(f"Skipped: {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

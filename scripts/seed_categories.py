"""Create the categories listed in config/categories.yaml that the database doesn't have yet.

    python -m scripts.seed_categories

Safe to run again; existing categories (including ones created in the app) are left alone.
"""

import sys

from config import seed_categories


def main() -> int:
    added = seed_categories()
    print(f"Added: {', '.join(added) or '(none; all present)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

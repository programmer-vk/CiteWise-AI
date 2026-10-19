"""Run the API server.

    python -m scripts.run_api                 # port from API_BASE_URL (default 8010), reloads on code changes
    python -m scripts.run_api --no-reload --port 8080

On Windows this selects an event loop that psycopg's async mode supports.
"""

import argparse
import sys
from urllib.parse import urlsplit

import uvicorn

from config import get_settings


def main() -> int:
    default_port = urlsplit(get_settings().api_base_url).port or 8010
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--no-reload", action="store_true")
    args = parser.parse_args()

    reload = not args.no_reload
    uvicorn.run(
        "src.api.main:app",
        host=args.host,
        port=args.port,
        reload=reload,
        reload_dirs=["src", "config", "prompts"] if reload else None,
        loop="src.api.loop:selector_loop" if sys.platform == "win32" else "auto",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

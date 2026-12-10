"""Replace Streamlit's branding in the page it serves before the app loads, with CiteWise's.

    python -m scripts.brand_ui            # run once per environment (the Dockerfile runs it at build time)

Streamlit serves a static index.html titled "Streamlit" with its own favicon until the app's script has run;
that is what a browser tab shows while loading and what link previews (chat apps, LinkedIn) read. This
rewrites the installed package's index.html (title, description, Open Graph tags), favicon and web manifest.
It is idempotent: running it again changes nothing.
"""

import json
import re
import shutil
import sys
from pathlib import Path

import streamlit

from config import PROJECT_ROOT

TITLE = "CiteWise"
DESCRIPTION = ("CiteWise: ask questions across company documents and get answers with citations. "
               "Hybrid search, re-ranking, guardrails and measured answer quality.")
ICONS = PROJECT_ROOT / "app" / "static"


def brand(static: Path) -> list[str]:
    changed = []
    index = static / "index.html"
    html = index.read_text(encoding="utf-8")
    branded = re.sub(r"<title>.*?</title>", f"<title>{TITLE}</title>", html, count=1, flags=re.S)
    # Drop the tags an earlier run added, so a changed description is applied too.
    branded = re.sub(r'\s*<meta (name="description"|property="og:[a-z]+"|name="theme-color")[^>]*/>', "", branded)
    meta = "\n    ".join([
        f'<meta name="description" content="{DESCRIPTION}" />',
        f'<meta property="og:title" content="{TITLE}" />',
        f'<meta property="og:description" content="{DESCRIPTION}" />',
        '<meta property="og:type" content="website" />',
        '<meta name="theme-color" content="#1f4e8c" />',
    ])
    branded = branded.replace("<title>", meta + "\n    <title>", 1)
    if branded != html:
        index.write_text(branded, encoding="utf-8")
        changed.append("index.html")

    favicon = static / "favicon.png"
    if favicon.read_bytes() != (ICONS / "favicon.png").read_bytes():
        shutil.copyfile(ICONS / "favicon.png", favicon)
        changed.append("favicon.png")

    manifest_path = static / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        wanted = {"name": TITLE, "short_name": TITLE, "theme_color": "#1f4e8c"}
        if any(manifest.get(k) != v for k, v in wanted.items()):
            manifest.update(wanted)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            changed.append("manifest.json")
    return changed


def main() -> int:
    static = Path(streamlit.__file__).parent / "static"
    changed = brand(static)
    print(f"Branded {static}: {', '.join(changed) or 'already up to date'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

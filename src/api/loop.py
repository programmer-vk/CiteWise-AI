"""Event loop for uvicorn on Windows.

psycopg's async mode can't run on the ProactorEventLoop that uvicorn uses on Windows.
Run with `--loop src.api.loop:selector_loop` (scripts/run_api.py does this). Linux needs nothing.
"""

import asyncio


def selector_loop() -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop()

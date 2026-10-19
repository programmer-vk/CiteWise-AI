"""LangSmith setup.

The LangSmith SDK and LangChain read their settings from environment variables,
while our Settings reads them from .env without exporting them. configure_tracing()
bridges the two and must run before the first traced call.
"""

import os

from langsmith import traceable

from config.settings import Settings, get_settings
from src.common.logger import get_logger

log = get_logger(__name__)

__all__ = ["configure_tracing", "traceable"]


def configure_tracing(settings: Settings | None = None, project: str | None = None) -> bool:
    """Export LangSmith env vars. Returns True when tracing is active."""
    settings = settings or get_settings()
    api_key = settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else ""

    if not settings.langsmith_tracing or not api_key:
        os.environ["LANGSMITH_TRACING"] = "false"
        if settings.langsmith_tracing:
            log.warning("LANGSMITH_TRACING is on but LANGSMITH_API_KEY is empty; tracing disabled")
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_PROJECT"] = project or settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    log.info("LangSmith tracing on (project=%s)", os.environ["LANGSMITH_PROJECT"])
    return True

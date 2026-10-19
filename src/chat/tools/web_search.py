"""Tavily web search, used only as a fallback (see PLAN.md, "Web search with Tavily")."""

from config.settings import Settings, get_settings
from src.common.logger import get_logger

log = get_logger(__name__)

MAX_CONTENT_CHARS = 1500


class WebSearch:
    def __init__(self, settings: Settings | None = None):
        settings = settings or get_settings()
        if not settings.web_search_available:
            raise RuntimeError("Web search needs TAVILY_API_KEY and WEB_SEARCH_ENABLED=true")
        from langchain_tavily import TavilySearch

        self._tool = TavilySearch(
            max_results=settings.tavily_max_results,
            search_depth=settings.tavily_search_depth,
            tavily_api_key=settings.tavily_api_key.get_secret_value(),
        )

    def search(self, query: str) -> list[dict]:
        try:
            response = self._tool.invoke({"query": query})
        except Exception as exc:  # noqa: BLE001 - web search is optional; answer without it
            log.warning("Tavily search failed: %s", exc)
            return []
        results = response.get("results", []) if isinstance(response, dict) else []
        return [
            {
                "title": r.get("title") or r.get("url", ""),
                "url": r.get("url", ""),
                "content": (r.get("content") or "")[:MAX_CONTENT_CHARS],
            }
            for r in results
            if r.get("url")
        ]

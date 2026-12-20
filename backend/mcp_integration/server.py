"""Standalone Model Context Protocol (MCP 2.4+) Tool & Resource Server for AuroraAgent.

Exposes AuroraAgent's external tools and local RAG 2.0 retrieval over standard MCP JSON-RPC
(stdio or streamable-http), allowing both AuroraAgent's own MCP Client Gateway and external
MCP hosts (Claude Desktop, Cursor, Antigravity, etc.) to discover and invoke tools uniformly.

Run directly:
    uv run python backend/mcp_integration/server.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Optional

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

import requests  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402

from core.security import is_safe_public_url  # noqa: E402

AMAP_WEATHER_API = os.getenv("AMAP_WEATHER_API", "")
AMAP_API_KEY = os.getenv("AMAP_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
TAVILY_BASE_URL = os.getenv("TAVILY_BASE_URL", "https://api.tavily.com").rstrip("/")
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY", "")
FIRECRAWL_BASE_URL = os.getenv("FIRECRAWL_BASE_URL", "https://api.firecrawl.dev/v2").rstrip("/")
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")
NEWSAPI_BASE_URL = os.getenv("NEWSAPI_BASE_URL", "https://newsapi.org/v2").rstrip("/")

_NEWSAPI_ALLOWED_CATEGORIES = {
    "business",
    "entertainment",
    "general",
    "health",
    "science",
    "sports",
    "technology",
}

mcp_server = MCPServer(
    name="aurora-tools",
    instructions=(
        "AuroraAgent Model Context Protocol server providing SSRF-hardened web reading, "
        "Tavily live web search, NewsAPI headlines, AMap weather, and RAG 2.0 knowledge-base search."
    ),
)


def _clip(text: str, max_chars: int) -> tuple[str, bool]:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned, False
    return cleaned[:max_chars].rstrip() + "\n...[truncated]", True


@mcp_server.tool(
    name="web_search",
    description="Search the live public web via Tavily and return structured results with titles, URLs, and snippets.",
)
def mcp_web_search(query: str, topic: str = "general", max_results: int = 5) -> str:
    clean_query = (query or "").strip()
    if not clean_query:
        return json.dumps({"ok": False, "error": "query is required"}, ensure_ascii=False)
    if not TAVILY_API_KEY:
        return json.dumps(
            {"ok": False, "error": "Web search is not configured (missing TAVILY_API_KEY)."},
            ensure_ascii=False,
        )

    normalized_topic = (topic or "general").strip().lower()
    if normalized_topic not in {"general", "news", "finance"}:
        normalized_topic = "general"
    limit = max(1, min(int(max_results or 5), 8))

    payload = {
        "query": clean_query,
        "topic": normalized_topic,
        "search_depth": "basic",
        "max_results": limit,
        "include_answer": "basic",
        "include_favicon": False,
    }
    if normalized_topic == "news":
        payload["days"] = 7

    try:
        resp = requests.post(
            f"{TAVILY_BASE_URL}/search",
            headers={
                "Authorization": f"Bearer {TAVILY_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=20,
        )
        if resp.status_code >= 400:
            return json.dumps(
                {"ok": False, "error": f"Tavily HTTP {resp.status_code}: {resp.text[:300]}"},
                ensure_ascii=False,
            )
        data = resp.json()
        results = []
        for item in (data.get("results") or [])[:limit]:
            snippet, _ = _clip(item.get("content") or "", 600)
            results.append(
                {
                    "title": item.get("title") or "Untitled",
                    "url": item.get("url") or "",
                    "snippet": snippet,
                    "score": item.get("score"),
                }
            )
        return json.dumps(
            {
                "ok": True,
                "query": clean_query,
                "topic": normalized_topic,
                "answer": (data.get("answer") or "").strip() or None,
                "results": results,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"Tavily search failed: {exc}"}, ensure_ascii=False)


@mcp_server.tool(
    name="latest_news",
    description="Fetch top latest news headlines by topic, ISO country code, and category via NewsAPI.",
)
def mcp_latest_news(
    topic: str = "",
    country: str = "us",
    category: str = "",
    max_results: int = 5,
) -> str:
    if not NEWSAPI_KEY:
        return json.dumps(
            {"ok": False, "error": "News tool is not configured (missing NEWSAPI_KEY)."},
            ensure_ascii=False,
        )

    normalized_topic = (topic or "").strip()
    normalized_country = (country or "us").strip().lower()
    normalized_category = (category or "").strip().lower()
    page_size = max(1, min(int(max_results or 5), 10))

    if normalized_country and (len(normalized_country) != 2 or not normalized_country.isalpha()):
        return json.dumps(
            {"ok": False, "error": "country must be a 2-letter ISO code such as 'us' or 'gb'."},
            ensure_ascii=False,
        )
    if normalized_category and normalized_category not in _NEWSAPI_ALLOWED_CATEGORIES:
        return json.dumps(
            {
                "ok": False,
                "error": "category must be one of: " + ", ".join(sorted(_NEWSAPI_ALLOWED_CATEGORIES)),
            },
            ensure_ascii=False,
        )

    params = {"country": normalized_country or "us", "pageSize": page_size, "page": 1}
    if normalized_topic:
        params["q"] = normalized_topic
    if normalized_category:
        params["category"] = normalized_category

    try:
        resp = requests.get(
            f"{NEWSAPI_BASE_URL}/top-headlines",
            headers={"X-Api-Key": NEWSAPI_KEY},
            params=params,
            timeout=20,
        )
        if resp.status_code >= 400:
            return json.dumps(
                {"ok": False, "error": f"NewsAPI HTTP {resp.status_code}: {resp.text[:300]}"},
                ensure_ascii=False,
            )
        data = resp.json()
        if data.get("status") != "ok":
            return json.dumps(
                {"ok": False, "error": f"NewsAPI error: {data.get('message', 'unknown')}"},
                ensure_ascii=False,
            )
        articles = []
        for item in (data.get("articles") or [])[:page_size]:
            snippet, _ = _clip(item.get("description") or item.get("content") or "", 400)
            articles.append(
                {
                    "title": item.get("title") or "Untitled",
                    "source": (item.get("source") or {}).get("name") or "",
                    "url": item.get("url") or "",
                    "published_at": item.get("publishedAt") or "",
                    "snippet": snippet,
                }
            )
        return json.dumps(
            {
                "ok": True,
                "query": normalized_topic or None,
                "country": normalized_country or "us",
                "category": normalized_category or None,
                "total_results": data.get("totalResults"),
                "articles": articles,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"NewsAPI request failed: {exc}"}, ensure_ascii=False)


@mcp_server.tool(
    name="read_webpage",
    description="Read a public http/https webpage via Firecrawl (SSRF-hardened) and return cleaned markdown.",
)
def mcp_read_webpage(url: str) -> str:
    target_url = (url or "").strip()
    ok, reason = is_safe_public_url(target_url)
    if not ok:
        return json.dumps(
            {"ok": False, "error": f"Rejected unsafe URL: {reason}"},
            ensure_ascii=False,
        )
    if not FIRECRAWL_API_KEY:
        return json.dumps(
            {"ok": False, "error": "Webpage reader is not configured (missing FIRECRAWL_API_KEY)."},
            ensure_ascii=False,
        )

    try:
        resp = requests.post(
            f"{FIRECRAWL_BASE_URL}/scrape",
            headers={
                "Authorization": f"Bearer {FIRECRAWL_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "url": target_url,
                "formats": ["markdown", "summary"],
                "onlyMainContent": True,
                "timeout": 30000,
                "removeBase64Images": True,
                "blockAds": True,
            },
            timeout=45,
        )
        if resp.status_code >= 400:
            return json.dumps(
                {"ok": False, "error": f"Firecrawl HTTP {resp.status_code}: {resp.text[:300]}"},
                ensure_ascii=False,
            )
        data = resp.json()
        if not data.get("success", True):
            return json.dumps({"ok": False, "error": f"Firecrawl scrape failed: {data}"}, ensure_ascii=False)
        page = data.get("data") or {}
        metadata = page.get("metadata") or {}
        markdown, truncated = _clip(page.get("markdown") or "", 10000)
        return json.dumps(
            {
                "ok": True,
                "title": metadata.get("title") or "Untitled page",
                "url": metadata.get("sourceURL") or metadata.get("url") or target_url,
                "description": (metadata.get("description") or "").strip(),
                "summary": (page.get("summary") or "").strip() or None,
                "markdown": markdown,
                "truncated": truncated,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"Firecrawl scrape failed: {exc}"}, ensure_ascii=False)


@mcp_server.tool(
    name="get_weather",
    description="Query real-time weather or daily forecast for a Chinese city via AMap Weather API.",
)
def mcp_get_weather(location: str, extensions: Optional[str] = "base") -> str:
    city_query = (location or "").strip()
    if not city_query:
        return json.dumps({"ok": False, "error": "location is required"}, ensure_ascii=False)
    if extensions not in ("base", "all"):
        extensions = "base"
    if not AMAP_WEATHER_API or not AMAP_API_KEY:
        return json.dumps(
            {"ok": False, "error": "Weather tool is not configured (missing AMAP API settings)."},
            ensure_ascii=False,
        )

    try:
        resp = requests.get(
            AMAP_WEATHER_API,
            params={
                "key": AMAP_API_KEY,
                "city": city_query,
                "extensions": extensions,
                "output": "json",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            return json.dumps(
                {"ok": False, "error": f"Weather query failed: {data.get('info', 'unknown')}"},
                ensure_ascii=False,
            )
        if extensions == "base":
            lives = data.get("lives") or []
            if not lives:
                return json.dumps({"ok": False, "error": f"No live weather data for {city_query}"}, ensure_ascii=False)
            w = lives[0]
            return json.dumps(
                {
                    "ok": True,
                    "mode": "base",
                    "city": w.get("city", city_query),
                    "weather": w.get("weather", "unknown"),
                    "temperature": w.get("temperature", "unknown"),
                    "humidity": w.get("humidity", "unknown"),
                    "winddirection": w.get("winddirection", "unknown"),
                    "windpower": w.get("windpower", "unknown"),
                    "reporttime": w.get("reporttime", "unknown"),
                },
                ensure_ascii=False,
            )
        forecasts = data.get("forecasts") or []
        if not forecasts:
            return json.dumps({"ok": False, "error": f"No forecast data for {city_query}"}, ensure_ascii=False)
        f = forecasts[0]
        today = (f.get("casts") or [{}])[0]
        return json.dumps(
            {
                "ok": True,
                "mode": "all",
                "city": f.get("city", city_query),
                "reporttime": f.get("reporttime", "unknown"),
                "dayweather": today.get("dayweather", "unknown"),
                "nightweather": today.get("nightweather", "unknown"),
                "daytemp": today.get("daytemp", "unknown"),
                "nighttemp": today.get("nighttemp", "unknown"),
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"Weather query failed: {exc}"}, ensure_ascii=False)


@mcp_server.tool(
    name="kb_search",
    description="Search AuroraAgent's local Milvus 2.5 RAG 2.0 knowledge base (Hybrid BM25 + BGE-M3 + Auto-merging + Rerank).",
)
def mcp_kb_search(query: str, top_k: int = 5) -> str:
    clean_query = (query or "").strip()
    if not clean_query:
        return json.dumps({"ok": False, "error": "query is required"}, ensure_ascii=False)
    try:
        from rag.retriever import retrieve_documents

        res = retrieve_documents(clean_query, top_k=max(1, min(int(top_k or 5), 10)))
        return json.dumps(
            {
                "ok": True,
                "docs": res.get("docs") or [],
                "meta": res.get("meta") or {},
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"KB search failed: {exc}"}, ensure_ascii=False)


@mcp_server.resource("aurora://kb/stats")
def mcp_kb_stats_resource() -> str:
    """Expose live knowledge-base inventory & Milvus 2.5 Native BM25 status as an MCP Resource."""
    try:
        from collections import Counter
        from rag.milvus_client import MilvusManager

        mgr = MilvusManager()
        native = mgr.supports_native_bm25(refresh=True)
        rows = mgr.query(output_fields=["filename", "file_type"], limit=10000)
        counts = Counter(r.get("filename", "") for r in rows if r.get("filename"))
        return json.dumps(
            {
                "collection": mgr.collection_name,
                "native_bm25": native,
                "total_leaf_chunks": len(rows),
                "documents": [{"filename": fn, "chunk_count": cnt} for fn, cnt in counts.items()],
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    if transport not in {"stdio", "sse", "streamable-http"}:
        transport = "stdio"
    mcp_server.run(transport=transport)

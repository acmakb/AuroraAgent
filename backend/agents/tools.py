"""Tool definitions and request-isolated execution context for AuroraAgent."""

from __future__ import annotations

import asyncio
import copy
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

from core.security import is_safe_public_url

load_dotenv()

AMAP_WEATHER_API = os.getenv("AMAP_WEATHER_API")
AMAP_API_KEY = os.getenv("AMAP_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
TAVILY_BASE_URL = os.getenv("TAVILY_BASE_URL", "https://api.tavily.com").rstrip("/")
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
FIRECRAWL_BASE_URL = os.getenv("FIRECRAWL_BASE_URL", "https://api.firecrawl.dev/v2").rstrip("/")
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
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


class TurnExecutionContext:
    """Thread-safe, request-scoped state for a single agent turn.

    Held inside a ContextVar so concurrent FastAPI requests, asyncio tasks, and
    LangGraph thread-pool tool workers for the same turn share this instance
    without leaking state across users or requests.
    """

    def __init__(self, step_queue=None, event_loop=None):
        self._lock = threading.RLock()
        self._tool_call_counts: dict[str, int] = {}
        self._step_queue = None
        self._step_loop = None
        self._rag_context: Optional[dict] = None
        if step_queue is not None:
            self.set_step_queue(step_queue, event_loop=event_loop)

    def try_acquire_tool_slot(self, tool_name: str, max_calls: int = 1) -> bool:
        with self._lock:
            current = self._tool_call_counts.get(tool_name, 0)
            if current >= max_calls:
                return False
            self._tool_call_counts[tool_name] = current + 1
            return True

    def get_tool_call_count(self, tool_name: str) -> int:
        with self._lock:
            return self._tool_call_counts.get(tool_name, 0)

    def reset_tool_guards(self) -> None:
        with self._lock:
            self._tool_call_counts.clear()

    def set_step_queue(self, queue, event_loop=None) -> None:
        with self._lock:
            self._step_queue = queue
            if queue is None:
                self._step_loop = None
                return
            if event_loop is not None:
                self._step_loop = event_loop
                return
            try:
                self._step_loop = asyncio.get_running_loop()
            except RuntimeError:
                self._step_loop = None

    def detach_step_queue(self) -> None:
        with self._lock:
            self._step_queue = None
            self._step_loop = None

    def _ensure_rag_trace_locked(self) -> dict:
        if not isinstance(self._rag_context, dict):
            self._rag_context = {}
        rag_trace = self._rag_context.get("rag_trace")
        if not isinstance(rag_trace, dict):
            rag_trace = {}
            self._rag_context["rag_trace"] = rag_trace
        rag_trace.setdefault("tool_used", True)
        rag_trace.setdefault("tool_name", "")
        rag_trace.setdefault("tool_sequence", [])
        rag_trace.setdefault("tool_steps", [])
        rag_trace.setdefault("tool_calls", [])
        return rag_trace

    @staticmethod
    def _refresh_tool_name(rag_trace: dict) -> None:
        sequence = [item for item in rag_trace.get("tool_sequence", []) if item]
        if not sequence:
            return
        rag_trace["tool_name"] = sequence[0] if len(sequence) == 1 else "multiple_tools"

    def emit_step(self, icon: str, label: str, detail: str = "") -> None:
        step = {"icon": icon, "label": label, "detail": detail}
        with self._lock:
            rag_trace = self._ensure_rag_trace_locked()
            rag_trace["tool_steps"].append(dict(step))
            queue = self._step_queue
            loop = self._step_loop

        if queue is None:
            return
        try:
            if loop is not None:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, step)
            else:
                queue.put_nowait(step)
        except Exception:
            pass

    def record_tool_call(
        self,
        name: str,
        *,
        input_summary: str = "",
        output_summary: str = "",
        url: str = "",
        **extra_fields,
    ) -> None:
        with self._lock:
            rag_trace = self._ensure_rag_trace_locked()
            if name not in rag_trace["tool_sequence"]:
                rag_trace["tool_sequence"].append(name)
            self._refresh_tool_name(rag_trace)

            rag_trace["tool_calls"].append(
                {
                    "name": name,
                    "input_summary": input_summary,
                    "output_summary": output_summary,
                    "url": url,
                }
            )
            for key, value in extra_fields.items():
                rag_trace[key] = value

    def merge_rag_context(self, context: dict) -> None:
        with self._lock:
            if not isinstance(context, dict):
                self._rag_context = context
                return

            existing = self._rag_context if isinstance(self._rag_context, dict) else {}
            merged = dict(existing)

            for key, value in context.items():
                if key != "rag_trace":
                    merged[key] = value

            incoming_trace = context.get("rag_trace")
            if isinstance(incoming_trace, dict):
                existing_trace = existing.get("rag_trace") if isinstance(existing.get("rag_trace"), dict) else {}
                rag_trace = dict(existing_trace)

                existing_sequence = list(rag_trace.get("tool_sequence") or [])
                existing_steps = list(rag_trace.get("tool_steps") or [])
                existing_calls = list(rag_trace.get("tool_calls") or [])

                for key, value in incoming_trace.items():
                    if key in {"tool_sequence", "tool_steps", "tool_calls"}:
                        continue
                    rag_trace[key] = value

                for item in incoming_trace.get("tool_sequence") or []:
                    if item and item not in existing_sequence:
                        existing_sequence.append(item)
                for step in incoming_trace.get("tool_steps") or []:
                    if step not in existing_steps:
                        existing_steps.append(step)
                for call in incoming_trace.get("tool_calls") or []:
                    existing_calls.append(call)

                rag_trace["tool_used"] = bool(rag_trace.get("tool_used", True))
                rag_trace["tool_sequence"] = existing_sequence
                rag_trace["tool_steps"] = existing_steps
                rag_trace["tool_calls"] = existing_calls
                self._refresh_tool_name(rag_trace)
                merged["rag_trace"] = rag_trace

            self._rag_context = merged

    def get_rag_context(self, clear: bool = True) -> Optional[dict]:
        with self._lock:
            context = copy.deepcopy(self._rag_context)
            if clear:
                self._rag_context = None
            return context

    def get_rag_trace(self, clear: bool = False) -> Optional[dict]:
        context = self.get_rag_context(clear=clear)
        if not isinstance(context, dict):
            return None
        rag_trace = context.get("rag_trace")
        return rag_trace if isinstance(rag_trace, dict) else None


_TURN_CONTEXT: ContextVar[Optional[TurnExecutionContext]] = ContextVar(
    "aurora_turn_execution_context",
    default=None,
)


def get_current_turn_context() -> Optional[TurnExecutionContext]:
    return _TURN_CONTEXT.get()


def bind_turn_context(ctx: TurnExecutionContext) -> TurnExecutionContext:
    """Bind an existing TurnExecutionContext into the current contextvars.Context."""
    _TURN_CONTEXT.set(ctx)
    return ctx


def _get_or_create_turn_context() -> TurnExecutionContext:
    ctx = _TURN_CONTEXT.get()
    if ctx is None:
        ctx = TurnExecutionContext()
        _TURN_CONTEXT.set(ctx)
    return ctx


@contextmanager
def turn_execution_context(step_queue=None, event_loop=None) -> Iterator[TurnExecutionContext]:
    """Bind an isolated TurnExecutionContext for the duration of one chat turn."""
    ctx = TurnExecutionContext(step_queue=step_queue, event_loop=event_loop)
    token = _TURN_CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        ctx.detach_step_queue()
        _TURN_CONTEXT.reset(token)


def _set_last_rag_context(context: dict) -> None:
    _get_or_create_turn_context().merge_rag_context(context)


def get_last_rag_context(clear: bool = True) -> Optional[dict]:
    ctx = _TURN_CONTEXT.get()
    if ctx is None:
        return None
    return ctx.get_rag_context(clear=clear)


def reset_tool_call_guards() -> None:
    _get_or_create_turn_context().reset_tool_guards()


def set_rag_step_queue(queue, event_loop=None) -> None:
    ctx = _TURN_CONTEXT.get()
    if queue is None:
        if ctx is not None:
            ctx.detach_step_queue()
        return
    _get_or_create_turn_context().set_step_queue(queue, event_loop=event_loop)


def emit_rag_step(icon: str, label: str, detail: str = "") -> None:
    ctx = _TURN_CONTEXT.get()
    if ctx is None:
        return
    ctx.emit_step(icon=icon, label=label, detail=detail)


def _record_tool_call(
    name: str,
    *,
    input_summary: str = "",
    output_summary: str = "",
    url: str = "",
    **extra_fields,
) -> None:
    _get_or_create_turn_context().record_tool_call(
        name,
        input_summary=input_summary,
        output_summary=output_summary,
        url=url,
        **extra_fields,
    )


def _clip_text(text: str, max_chars: int) -> tuple[str, bool]:
    content = (text or "").strip()
    if len(content) <= max_chars:
        return content, False
    return content[:max_chars].rstrip() + "\n...[truncated]", True


def _error_text(prefix: str, response: requests.Response) -> str:
    body, _ = _clip_text(response.text or "", 600)
    return f"{prefix} (HTTP {response.status_code}): {body or 'empty response body'}"


def _normalize_page_size(value: int, *, default: int = 5, minimum: int = 1, maximum: int = 10) -> int:
    try:
        page_size = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(page_size, maximum))


@tool("get_current_weather")
def get_current_weather(location: str, extensions: Optional[str] = "base") -> str:
    """Get current weather information for a city using the configured AMap weather API."""
    ctx = _get_or_create_turn_context()
    if not ctx.try_acquire_tool_slot("get_current_weather", max_calls=2):
        return (
            "TOOL_CALL_LIMIT_REACHED: get_current_weather has reached its per-turn call limit. "
            "Use the weather results already retrieved and provide the final answer."
        )

    if not location:
        return "location is required"
    if extensions not in ("base", "all"):
        return "extensions must be either 'base' or 'all'"
    if not AMAP_WEATHER_API or not AMAP_API_KEY:
        return "Weather tool is not configured. Missing AMAP_WEATHER_API or AMAP_API_KEY."

    emit_rag_step("🌤️", "Querying weather", _clip_text(location, 60)[0])

    params = {
        "key": AMAP_API_KEY,
        "city": location,
        "extensions": extensions,
        "output": "json",
    }

    try:
        response = requests.get(AMAP_WEATHER_API, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        if data.get("status") != "1":
            return f"Weather query failed: {data.get('info', 'unknown error')}"

        if extensions == "base":
            lives = data.get("lives", [])
            if not lives:
                return f"No live weather data found for {location}."
            weather = lives[0]
            city = weather.get("city", location)
            summary = f"{city}: {weather.get('weather', 'unknown')} {weather.get('temperature', 'unknown')}°C"
            _record_tool_call(
                "get_current_weather",
                input_summary=_clip_text(location, 80)[0],
                output_summary=summary,
            )
            return (
                f"City: {city}\n"
                f"Weather: {weather.get('weather', 'unknown')}\n"
                f"Temperature: {weather.get('temperature', 'unknown')} C\n"
                f"Humidity: {weather.get('humidity', 'unknown')}%\n"
                f"Wind Direction: {weather.get('winddirection', 'unknown')}\n"
                f"Wind Power: {weather.get('windpower', 'unknown')}\n"
                f"Updated At: {weather.get('reporttime', 'unknown')}"
            )

        forecasts = data.get("forecasts", [])
        if not forecasts:
            return f"No forecast data found for {location}."
        forecast = forecasts[0]
        today = (forecast.get("casts") or [{}])[0]
        city = forecast.get("city", location)
        _record_tool_call(
            "get_current_weather",
            input_summary=_clip_text(f"{location} (forecast)", 80)[0],
            output_summary=f"{city}: {today.get('dayweather', 'unknown')} / {today.get('nightweather', 'unknown')}",
        )
        return (
            f"City: {city}\n"
            f"Updated At: {forecast.get('reporttime', 'unknown')}\n"
            f"Day Weather: {today.get('dayweather', 'unknown')}\n"
            f"Night Weather: {today.get('nightweather', 'unknown')}\n"
            f"Temperature Range: {today.get('nighttemp', 'unknown')}~{today.get('daytemp', 'unknown')} C"
        )
    except requests.exceptions.Timeout:
        return "Weather request timed out."
    except requests.exceptions.RequestException as exc:
        return f"Weather request failed: {exc}"
    except Exception as exc:
        return f"Weather parsing failed: {exc}"


@tool("search_knowledge_base")
def search_knowledge_base(query: str) -> str:
    """Search the local knowledge base using hybrid retrieval over the indexed documents."""
    ctx = _get_or_create_turn_context()
    if not ctx.try_acquire_tool_slot("search_knowledge_base", max_calls=1):
        return (
            "TOOL_CALL_LIMIT_REACHED: search_knowledge_base has already been called once in this turn. "
            "Use the existing retrieval result and provide the final answer directly."
        )

    from rag.pipeline import run_rag_graph

    rag_result = run_rag_graph(query)

    docs = rag_result.get("docs", []) if isinstance(rag_result, dict) else []
    rag_trace = rag_result.get("rag_trace", {}) if isinstance(rag_result, dict) else {}
    if not isinstance(rag_trace, dict):
        rag_trace = {}

    if rag_trace:
        ctx.merge_rag_context({"rag_trace": rag_trace})
    ctx.record_tool_call(
        "search_knowledge_base",
        input_summary=_clip_text(query, 120)[0],
        output_summary=f"{len(docs)} retrieved chunk(s)",
        url="",
    )

    if not docs:
        return "No relevant documents found in the knowledge base."

    formatted = []
    for index, result in enumerate(docs, 1):
        source = result.get("filename", "Unknown")
        page = result.get("page_number", "N/A")
        text = result.get("text", "")
        formatted.append(f"[{index}] {source} (Page {page}):\n{text}")

    return "Retrieved Chunks:\n" + "\n\n---\n\n".join(formatted)


@tool("search_web")
def search_web(query: str, topic: str = "general") -> str:
    """Search the live web for recent or public information. Use this for current events, external facts, or web discovery."""
    ctx = _get_or_create_turn_context()
    if not ctx.try_acquire_tool_slot("search_web", max_calls=1):
        return (
            "TOOL_CALL_LIMIT_REACHED: search_web has already been called once in this turn. "
            "Use the returned search results, and if needed call read_webpage once for a single URL before answering."
        )

    if not query.strip():
        return "query is required"
    if not TAVILY_API_KEY:
        return "Web search tool is not configured. Missing TAVILY_API_KEY."

    normalized_topic = (topic or "general").strip().lower()
    if normalized_topic not in {"general", "news", "finance"}:
        normalized_topic = "general"

    emit_rag_step("🌐", "Searching the web", _clip_text(query, 80)[0])

    payload = {
        "query": query,
        "topic": normalized_topic,
        "search_depth": "basic",
        "max_results": 5,
        "include_answer": "basic",
        "include_favicon": False,
    }
    if normalized_topic == "news":
        payload["days"] = 7

    headers = {
        "Authorization": f"Bearer {TAVILY_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            f"{TAVILY_BASE_URL}/search",
            headers=headers,
            json=payload,
            timeout=20,
        )
        if response.status_code >= 400:
            return _error_text("Tavily search failed", response)

        data = response.json()
        results = data.get("results") or []
        answer = (data.get("answer") or "").strip()
        summarized_results = [
            {
                "title": item.get("title") or "Untitled",
                "url": item.get("url") or "",
                "snippet": _clip_text(item.get("content") or "", 240)[0],
            }
            for item in results[:5]
        ]
        _record_tool_call(
            "search_web",
            input_summary=_clip_text(query, 120)[0],
            output_summary=f"{len(results)} result(s)",
            web_search_query=query,
            web_search_topic=normalized_topic,
            web_results=summarized_results,
            web_answer=answer or None,
        )
        if not results:
            return "No useful web results found."

        lines = [
            f"Web Search Query: {query}",
            f"Topic: {normalized_topic}",
        ]
        if answer:
            lines.extend(["", f"Suggested Answer: {answer}"])

        lines.append("")
        lines.append("Top Results:")

        for index, item in enumerate(results, 1):
            title = item.get("title") or "Untitled"
            url = item.get("url") or ""
            snippet, _ = _clip_text(item.get("content") or "", 700)
            score = item.get("score")
            lines.append(f"[{index}] {title}")
            if url:
                lines.append(f"URL: {url}")
            if score is not None:
                lines.append(f"Score: {score}")
            if snippet:
                lines.append(f"Snippet: {snippet}")
            lines.append("")

        lines.append(
            "If you need deeper page content, call read_webpage with one of the returned URLs. Otherwise answer directly with citations."
        )
        return "\n".join(lines).strip()
    except requests.exceptions.Timeout:
        return "Tavily search timed out."
    except requests.exceptions.RequestException as exc:
        return f"Tavily search request failed: {exc}"
    except Exception as exc:
        return f"Tavily search parsing failed: {exc}"


@tool("get_latest_news")
def get_latest_news(
    topic: str = "",
    country: str = "us",
    category: str = "",
    max_results: int = 5,
) -> str:
    """Get the latest news headlines for a topic and country using NewsAPI top headlines."""
    ctx = _get_or_create_turn_context()
    if not ctx.try_acquire_tool_slot("get_latest_news", max_calls=1):
        return (
            "TOOL_CALL_LIMIT_REACHED: get_latest_news has already been called once in this turn. "
            "Use the returned headlines, and if needed call read_webpage once for a single article URL before answering."
        )

    if not NEWSAPI_KEY:
        return "Latest news tool is not configured. Missing NEWSAPI_KEY."

    normalized_topic = (topic or "").strip()
    normalized_country = (country or "us").strip().lower()
    normalized_category = (category or "").strip().lower()
    page_size = _normalize_page_size(max_results)

    if normalized_country and (len(normalized_country) != 2 or not normalized_country.isalpha()):
        return "country must be a 2-letter ISO 3166-1 code such as 'us' or 'gb'."
    if normalized_category and normalized_category not in _NEWSAPI_ALLOWED_CATEGORIES:
        return (
            "category must be one of: "
            + ", ".join(sorted(_NEWSAPI_ALLOWED_CATEGORIES))
        )

    step_detail_parts = []
    if normalized_topic:
        step_detail_parts.append(_clip_text(normalized_topic, 60)[0])
    if normalized_country:
        step_detail_parts.append(normalized_country.upper())
    if normalized_category:
        step_detail_parts.append(normalized_category)
    emit_rag_step("N", "Fetching latest news", " | ".join(step_detail_parts))

    headers = {
        "X-Api-Key": NEWSAPI_KEY,
    }
    params = {
        "country": normalized_country or "us",
        "pageSize": page_size,
        "page": 1,
    }
    if normalized_topic:
        params["q"] = normalized_topic
    if normalized_category:
        params["category"] = normalized_category

    try:
        response = requests.get(
            f"{NEWSAPI_BASE_URL}/top-headlines",
            headers=headers,
            params=params,
            timeout=20,
        )
        if response.status_code >= 400:
            return _error_text("NewsAPI top headlines failed", response)

        data = response.json()
        if data.get("status") != "ok":
            code = data.get("code") or "unknown_error"
            message = data.get("message") or "Unknown NewsAPI error"
            return f"NewsAPI top headlines failed: {code} - {message}"

        articles = data.get("articles") or []
        total_results = data.get("totalResults")
        summarized_articles = []
        for item in articles[:page_size]:
            title = item.get("title") or "Untitled"
            description = item.get("description") or ""
            content = item.get("content") or ""
            snippet_source = description or content
            summarized_articles.append(
                {
                    "title": title,
                    "source": (item.get("source") or {}).get("name") or "",
                    "url": item.get("url") or "",
                    "published_at": item.get("publishedAt") or "",
                    "snippet": _clip_text(snippet_source, 240)[0],
                }
            )

        request_summary_parts = []
        if normalized_topic:
            request_summary_parts.append(f"topic={_clip_text(normalized_topic, 80)[0]}")
        request_summary_parts.append(f"country={normalized_country or 'us'}")
        if normalized_category:
            request_summary_parts.append(f"category={normalized_category}")

        output_summary = f"{len(articles)} headline(s)"
        if total_results is not None:
            output_summary += f", totalResults={total_results}"

        _record_tool_call(
            "get_latest_news",
            input_summary=", ".join(request_summary_parts),
            output_summary=output_summary,
            news_query=normalized_topic or None,
            news_country=normalized_country or "us",
            news_category=normalized_category or None,
            news_total_results=total_results,
            news_results=summarized_articles,
        )

        if not articles:
            return "No matching news headlines were found."

        lines = [
            "Latest News Headlines:",
            f"Country: {(normalized_country or 'us').upper()}",
        ]
        if normalized_topic:
            lines.append(f"Topic: {normalized_topic}")
        if normalized_category:
            lines.append(f"Category: {normalized_category}")
        if total_results is not None:
            lines.append(f"Total Results Available: {total_results}")
        lines.extend(["", "Top Headlines:"])

        for index, item in enumerate(articles[:page_size], 1):
            title = item.get("title") or "Untitled"
            source_name = (item.get("source") or {}).get("name") or "Unknown source"
            published_at = item.get("publishedAt") or "unknown"
            url = item.get("url") or ""
            description = item.get("description") or ""
            content = item.get("content") or ""
            snippet, _ = _clip_text(description or content, 700)

            lines.append(f"[{index}] {title}")
            lines.append(f"Source: {source_name}")
            lines.append(f"Published At (UTC): {published_at}")
            if url:
                lines.append(f"URL: {url}")
            if snippet:
                lines.append(f"Summary: {snippet}")
            lines.append("")

        lines.append(
            "If you need the full content of one article, call read_webpage with one returned URL. Otherwise answer directly and cite the sources."
        )
        return "\n".join(lines).strip()
    except requests.exceptions.Timeout:
        return "NewsAPI request timed out."
    except requests.exceptions.RequestException as exc:
        return f"NewsAPI request failed: {exc}"
    except Exception as exc:
        return f"NewsAPI parsing failed: {exc}"


@tool("read_webpage")
def read_webpage(url: str) -> str:
    """Read a public web page and return clean markdown content. Use this when the user provides a URL or after search_web returns a promising page."""
    ctx = _get_or_create_turn_context()
    if not ctx.try_acquire_tool_slot("read_webpage", max_calls=1):
        return (
            "TOOL_CALL_LIMIT_REACHED: read_webpage has already been called once in this turn. "
            "Use the retrieved page content and provide the final answer."
        )

    target_url = (url or "").strip()
    is_valid, reason = is_safe_public_url(target_url)
    if not is_valid:
        return f"read_webpage rejected unsafe URL: {reason}"
    if not FIRECRAWL_API_KEY:
        return "Webpage reader tool is not configured. Missing FIRECRAWL_API_KEY."

    emit_rag_step("📄", "Reading webpage", _clip_text(target_url, 100)[0])

    headers = {
        "Authorization": f"Bearer {FIRECRAWL_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "url": target_url,
        "formats": ["markdown", "summary"],
        "onlyMainContent": True,
        "timeout": 30000,
        "removeBase64Images": True,
        "blockAds": True,
    }

    try:
        response = requests.post(
            f"{FIRECRAWL_BASE_URL}/scrape",
            headers=headers,
            json=payload,
            timeout=45,
        )
        if response.status_code >= 400:
            return _error_text("Firecrawl scrape failed", response)

        data = response.json()
        if not data.get("success", True):
            return f"Firecrawl scrape failed: {data}"

        page = data.get("data") or {}
        metadata = page.get("metadata") or {}
        title = metadata.get("title") or "Untitled page"
        description = (metadata.get("description") or "").strip()
        resolved_url = metadata.get("sourceURL") or metadata.get("url") or target_url
        summary = (page.get("summary") or "").strip()
        markdown, truncated = _clip_text(page.get("markdown") or "", 12000)
        _record_tool_call(
            "read_webpage",
            input_summary=_clip_text(target_url, 120)[0],
            output_summary=_clip_text(summary or title, 180)[0],
            url=resolved_url,
            webpage_url=resolved_url,
            webpage_title=title,
            webpage_summary=summary or None,
        )

        if not markdown:
            return f"Firecrawl returned no readable markdown content for {target_url}."

        lines = [
            f"Title: {title}",
            f"URL: {resolved_url}",
        ]
        if description:
            lines.append(f"Description: {description}")
        if summary:
            lines.extend(["", f"Summary: {summary}"])
        lines.extend(["", "Markdown Content:", markdown])
        if truncated:
            lines.append("")
            lines.append("Note: The webpage content was truncated before being returned to the model.")
        return "\n".join(lines).strip()
    except requests.exceptions.Timeout:
        return "Firecrawl scrape timed out."
    except requests.exceptions.RequestException as exc:
        return f"Firecrawl scrape request failed: {exc}"
    except Exception as exc:
        return f"Firecrawl scrape parsing failed: {exc}"

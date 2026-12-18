"""Anthropic-style Contextual Retrieval enrichment for leaf chunks prior to hybrid indexing.

Prepends a concise situational header (`context_prefix`) to each leaf chunk so both
dense embeddings (BGE-M3) and Milvus 2.5 native BM25 full-text indexes capture document-level
and section-level semantics instead of indexing isolated fragments.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import re
from typing import Callable, Iterable, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

CONTEXTUAL_RETRIEVAL_ENABLED = (
    os.getenv("CONTEXTUAL_RETRIEVAL_ENABLED", "true").strip().lower() != "false"
)
CONTEXTUAL_RETRIEVAL_MODE = os.getenv("CONTEXTUAL_RETRIEVAL_MODE", "auto").strip().lower()
CONTEXTUAL_MAX_WORKERS = max(1, int(os.getenv("CONTEXTUAL_MAX_WORKERS", "4")))
CONTEXTUAL_PREFIX_MAX_CHARS = max(80, int(os.getenv("CONTEXTUAL_PREFIX_MAX_CHARS", "320")))

_HEADING_RE = re.compile(
    r"^(?:"
    r"第[一二三四五六七八九十百0-9]+[章节部分篇]"
    r"|[0-9]+(?:\.[0-9]+){0,3}\s+\S+"
    r"|[一二三四五六七八九十]+[、.]\s*\S+"
    r"|#{1,4}\s+\S+"
    r"|(?:Abstract|Introduction|Method|Methodology|Experiments?|Results?|Conclusion|References|摘要|引言|结论|参考文献)\b"
    r")",
    re.IGNORECASE,
)

_context_llm = None


def _get_context_llm():
    global _context_llm
    api_key = os.getenv("ARK_API_KEY")
    model_name = os.getenv("CONTEXTUAL_MODEL") or os.getenv("GRADE_MODEL") or os.getenv("MODEL")
    base_url = os.getenv("BASE_URL")
    if not api_key or not model_name:
        return None
    if _context_llm is None:
        from langchain.chat_models import init_chat_model

        _context_llm = init_chat_model(
            model=model_name,
            model_provider="openai",
            api_key=api_key,
            base_url=base_url,
            temperature=0.0,
            timeout=25,
        )
    return _context_llm


def build_indexed_text(text: str, context_prefix: str = "") -> str:
    """Combine optional situational context prefix with raw chunk text for indexing."""
    clean_text = (text or "").strip()
    clean_prefix = (context_prefix or "").strip()
    if not clean_prefix:
        return clean_text
    return f"{clean_prefix}\n\n{clean_text}"


def _extract_document_outline(docs: list[dict], max_chars: int = 1600) -> tuple[str, dict[int, str]]:
    """Build a compact document outline (title + opening + headings) and per-page topic hints."""
    if not docs:
        return "", {}

    # Prefer L1 chunks for compact page-level summary; fall back to all chunks.
    l1_docs = [d for d in docs if int(d.get("chunk_level", 0) or 0) == 1]
    source_docs = l1_docs or docs

    by_page: dict[int, list[str]] = {}
    for d in source_docs:
        page = int(d.get("page_number", 0) or 0)
        text = (d.get("text") or "").strip()
        if text:
            by_page.setdefault(page, []).append(text)

    ordered_pages = sorted(by_page.keys())
    filename = str(source_docs[0].get("filename") or "document")
    file_type = str(source_docs[0].get("file_type") or "")

    # Extract title/opening from earliest page
    opening_lines: list[str] = []
    if ordered_pages:
        first_page_text = "\n".join(by_page[ordered_pages[0]])
        for line in first_page_text.splitlines():
            cleaned = line.strip()
            if cleaned:
                opening_lines.append(cleaned)
            if len(" ".join(opening_lines)) >= 280:
                break
    doc_title = " ".join(opening_lines[:3])[:160]

    headings: list[str] = []
    page_headings: dict[int, str] = {}
    last_heading = ""

    for page in ordered_pages:
        page_text = "\n".join(by_page[page])
        found_on_page = ""
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line or len(line) > 90:
                continue
            if _HEADING_RE.match(line):
                found_on_page = line
                last_heading = line
                entry = f"P{page + 1}: {line}"
                if entry not in headings:
                    headings.append(entry)
                break
        page_headings[page] = found_on_page or last_heading

    outline_parts = [f"文档名: {filename} ({file_type})"]
    if doc_title:
        outline_parts.append(f"标题与导语: {doc_title}")
    if headings:
        outline_parts.append("章节脉络: " + " | ".join(headings[:16]))

    outline = "\n".join(outline_parts)
    if len(outline) > max_chars:
        outline = outline[:max_chars].rstrip() + "..."
    return outline, page_headings


def _build_heuristic_prefix(
    doc: dict,
    *,
    doc_title: str,
    page_heading: str,
    parent_map: dict[str, dict],
) -> str:
    """Fast, zero-LLM-cost situational header derived from document title, section, and parent chunk."""
    filename = str(doc.get("filename") or "").strip()
    page_number = int(doc.get("page_number", 0) or 0) + 1

    parts = [f"来源文档《{filename}》第{page_number}页"]
    if doc_title:
        short_title = re.sub(r"\s+", " ", doc_title).strip()[:90]
        parts.append(f"主题: {short_title}")
    if page_heading:
        parts.append(f"章节: {page_heading[:70]}")

    parent_id = (doc.get("parent_chunk_id") or "").strip()
    parent_doc = parent_map.get(parent_id)
    if parent_doc:
        parent_text = re.sub(r"\s+", " ", str(parent_doc.get("text") or "")).strip()
        chunk_text = re.sub(r"\s+", " ", str(doc.get("text") or "")).strip()
        if parent_text and chunk_text and parent_text != chunk_text:
            # Extract leading anchor sentence from parent chunk if distinct from leaf start.
            anchor = parent_text[:100].strip()
            if anchor and not chunk_text.startswith(anchor[:35]):
                parts.append(f"上文语境: {anchor}")

    prefix = "；".join(parts)
    if len(prefix) > CONTEXTUAL_PREFIX_MAX_CHARS:
        prefix = prefix[:CONTEXTUAL_PREFIX_MAX_CHARS].rstrip()
    return f"[上下文] {prefix}"


def _build_llm_prefix(llm, outline: str, parent_excerpt: str, chunk_text: str) -> str:
    """Generate an Anthropic-style 1-2 sentence situational context header for a leaf chunk."""
    prompt = (
        "你是检索增强系统（Contextual Retrieval）的索引构建器。\n"
        "请根据文档概览和父级段落上下文，为下面的切片生成一句简洁的定位说明（40~100字），"
        "交代它所属文档主题、章节/模块以及核心实体、方法或指标，方便稠密向量与 BM25 精确检索。\n"
        "要求：只输出这句定位说明，不要加引号、编号或多余解释。\n\n"
        f"<document_outline>\n{outline}\n</document_outline>\n\n"
        f"<parent_context>\n{parent_excerpt[:700]}\n</parent_context>\n\n"
        f"<chunk>\n{chunk_text[:800]}\n</chunk>"
    )
    resp = llm.invoke(prompt)
    content = str(getattr(resp, "content", "") or "").strip()
    content = re.sub(r"\s+", " ", content).strip().strip('"').strip("'")
    if len(content) > CONTEXTUAL_PREFIX_MAX_CHARS:
        content = content[:CONTEXTUAL_PREFIX_MAX_CHARS].rstrip()
    return f"[上下文] {content}" if content else ""


def enrich_chunks_with_context(
    all_docs: list[dict],
    *,
    enabled: Optional[bool] = None,
    mode: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    llm=None,
) -> list[dict]:
    """Attach `context_prefix` and `indexed_text` to leaf chunks (level 3) in place & return copies.

    Modes:
      - "disabled" / enabled=False: no prefix; `indexed_text == text`.
      - "heuristic": deterministic structural contextualization (zero LLM calls).
      - "llm": concurrent LLM situational headers with heuristic fallback per chunk.
      - "auto": uses "llm" when an LLM client is available, otherwise "heuristic".
    """
    use_enabled = CONTEXTUAL_RETRIEVAL_ENABLED if enabled is None else bool(enabled)
    resolved_mode = (mode or CONTEXTUAL_RETRIEVAL_MODE or "auto").strip().lower()

    enriched = [dict(doc) for doc in all_docs]
    if not enriched:
        return enriched

    if not use_enabled or resolved_mode in {"off", "none", "disabled", "false"}:
        for doc in enriched:
            doc["context_prefix"] = ""
            doc["indexed_text"] = build_indexed_text(doc.get("text", ""), "")
        return enriched

    parent_map = {
        str(doc.get("chunk_id") or ""): doc
        for doc in enriched
        if int(doc.get("chunk_level", 0) or 0) in (1, 2) and doc.get("chunk_id")
    }
    outline, page_headings = _extract_document_outline(enriched)
    first_title_line = ""
    for line in outline.splitlines():
        if line.startswith("标题与导语:"):
            first_title_line = line.split(":", 1)[1].strip()
            break

    leaf_indices = [
        idx for idx, doc in enumerate(enriched) if int(doc.get("chunk_level", 0) or 0) == 3
    ]
    # Non-leaf chunks keep empty context_prefix
    for idx, doc in enumerate(enriched):
        if idx not in leaf_indices:
            doc["context_prefix"] = ""
            doc["indexed_text"] = build_indexed_text(doc.get("text", ""), "")

    if not leaf_indices:
        return enriched

    active_llm = None
    if resolved_mode in {"llm", "auto"}:
        active_llm = llm if llm is not None else _get_context_llm()
        if resolved_mode == "auto" and active_llm is None:
            resolved_mode = "heuristic"

    total_leaves = len(leaf_indices)

    if resolved_mode == "heuristic" or active_llm is None:
        for done, idx in enumerate(leaf_indices, start=1):
            doc = enriched[idx]
            page = int(doc.get("page_number", 0) or 0)
            prefix = _build_heuristic_prefix(
                doc,
                doc_title=first_title_line,
                page_heading=page_headings.get(page, ""),
                parent_map=parent_map,
            )
            doc["context_prefix"] = prefix
            doc["indexed_text"] = build_indexed_text(doc.get("text", ""), prefix)
            if progress_callback:
                progress_callback(done, total_leaves)
        return enriched

    def _enrich_one(idx: int) -> tuple[int, str]:
        doc = enriched[idx]
        page = int(doc.get("page_number", 0) or 0)
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        parent_doc = parent_map.get(parent_id)
        parent_excerpt = str(parent_doc.get("text") or "") if parent_doc else ""
        try:
            prefix = _build_llm_prefix(active_llm, outline, parent_excerpt, doc.get("text", ""))
            if prefix:
                return idx, prefix
        except Exception as exc:
            logger.debug("LLM contextual enrichment failed for chunk %s: %s", doc.get("chunk_id"), exc)

        fallback = _build_heuristic_prefix(
            doc,
            doc_title=first_title_line,
            page_heading=page_headings.get(page, ""),
            parent_map=parent_map,
        )
        return idx, fallback

    completed = 0
    with ThreadPoolExecutor(max_workers=min(CONTEXTUAL_MAX_WORKERS, total_leaves)) as pool:
        futures: Iterable = [pool.submit(_enrich_one, idx) for idx in leaf_indices]
        for fut in as_completed(futures):
            idx, prefix = fut.result()
            doc = enriched[idx]
            doc["context_prefix"] = prefix
            doc["indexed_text"] = build_indexed_text(doc.get("text", ""), prefix)
            completed += 1
            if progress_callback:
                progress_callback(completed, total_leaves)

    return enriched

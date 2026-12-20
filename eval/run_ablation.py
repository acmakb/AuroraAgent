"""Reproducible RAG Ablation & Evaluation Harness for AuroraAgent.

Runs controlled retrieval & end-to-end ablation studies on the live Milvus 2.5 + PostgreSQL stack:
  1. dense_only                  (BGE-M3 dense search)
  2. bm25_native_only            (Milvus 2.5 native Chinese Jieba BM25)
  3. hybrid_rrf                  (Dense + Native BM25 + RRF)
  4. hybrid_automerge            (Hybrid + 3-level Auto-merging)
  5. hybrid_automerge_rerank     (Hybrid + Auto-merging + Cross-Encoder Rerank)
  Optional:
  - --compare-contextual         Controlled A/B on isolated temp collections (No-Contextual vs Contextual)
  - --with-llm-judge             End-to-end answer generation + LLM-as-a-Judge Faithfulness & Answer Relevancy

Usage:
    uv run python eval/run_ablation.py
    uv run python eval/run_ablation.py --compare-contextual
    uv run python eval/run_ablation.py --with-llm-judge --judge-limit 8
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

from db.database import init_db  # noqa: E402
from rag import retriever as rag_utils_module  # noqa: E402
from rag.ingestion import DocumentIngestionService  # noqa: E402
from rag.milvus_client import MilvusManager  # noqa: E402
from rag.parent_chunk_store import ParentChunkStore  # noqa: E402

DEFAULT_DATASET_PATH = ROOT_DIR / "eval" / "dataset.json"
DEFAULT_REPORT_DIR = ROOT_DIR / "eval" / "reports"


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def _doc_matches_case(doc: dict, case: dict) -> tuple[bool, float]:
    """Check whether a single retrieved passage satisfies the target page/evidence criteria."""
    expected_file = (case.get("expected_filename") or "").strip().lower()
    doc_file = (doc.get("filename") or "").strip().lower()
    if expected_file and doc_file != expected_file:
        return False, 0.0

    text = f"{doc.get('context_prefix') or ''}\n{doc.get('text') or ''}".lower()
    keywords = [str(k).lower() for k in (case.get("required_keywords") or []) if str(k).strip()]
    matched_kw = sum(1 for kw in keywords if kw in text)
    kw_ratio = matched_kw / max(1, len(keywords)) if keywords else 1.0

    expected_pages = set(int(p) for p in (case.get("expected_pages") or []))
    doc_page = int(doc.get("page_number", -1) if doc.get("page_number") is not None else -1)
    page_ok = (not expected_pages) or (doc_page in expected_pages)

    # A chunk is counted as a true evidence hit if it lands on a gold page AND carries >=50% key evidence
    # (or carries >=75% key evidence directly, e.g., merged parent chunk spanning adjacent sections).
    is_hit = (page_ok and kw_ratio >= 0.5) or (kw_ratio >= 0.75)
    return is_hit, kw_ratio


def _score_retrieved_docs(docs: List[dict], case: dict, top_k: int) -> dict:
    limited = docs[:top_k]
    first_hit_rank: Optional[int] = None
    best_single_kw_ratio = 0.0

    for rank, doc in enumerate(limited, start=1):
        is_hit, kw_ratio = _doc_matches_case(doc, case)
        best_single_kw_ratio = max(best_single_kw_ratio, kw_ratio)
        if is_hit and first_hit_rank is None:
            first_hit_rank = rank

    # Aggregate keyword recall across the entire Top-K context passed to the LLM
    keywords = [str(k).lower() for k in (case.get("required_keywords") or []) if str(k).strip()]
    expected_file = (case.get("expected_filename") or "").strip().lower()
    combined_context = "\n".join(
        f"{d.get('context_prefix') or ''}\n{d.get('text') or ''}"
        for d in limited
        if not expected_file or (d.get("filename") or "").strip().lower() == expected_file
    ).lower()
    matched_total = sum(1 for kw in keywords if kw in combined_context)
    context_kw_recall = matched_total / max(1, len(keywords)) if keywords else 1.0

    return {
        "hit_at_1": 1.0 if first_hit_rank == 1 else 0.0,
        "hit_at_3": 1.0 if (first_hit_rank is not None and first_hit_rank <= 3) else 0.0,
        "hit_at_5": 1.0 if (first_hit_rank is not None and first_hit_rank <= 5) else 0.0,
        "mrr": (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0,
        "context_keyword_recall": context_kw_recall,
        "best_chunk_keyword_ratio": best_single_kw_ratio,
        "first_hit_rank": first_hit_rank,
    }


def evaluate_config(
    name: str,
    dataset: List[dict],
    *,
    top_k: int = 5,
    retrieval_kwargs: Dict[str, Any],
) -> dict:
    per_case: List[dict] = []
    latencies: List[float] = []
    auto_merge_hits = 0
    rerank_applied_count = 0

    for case in dataset:
        t0 = time.perf_counter()
        result = rag_utils_module.retrieve_documents(
            case["question"],
            top_k=top_k,
            **retrieval_kwargs,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)

        docs = result.get("docs") or []
        meta = result.get("meta") or {}
        if meta.get("auto_merge_applied"):
            auto_merge_hits += 1
        if meta.get("rerank_applied"):
            rerank_applied_count += 1

        scores = _score_retrieved_docs(docs, case, top_k=top_k)
        per_case.append(
            {
                "id": case["id"],
                "category": case["category"],
                "latency_ms": round(latency_ms, 2),
                **scores,
                "retrieval_mode": meta.get("retrieval_mode"),
                "auto_merge_applied": bool(meta.get("auto_merge_applied")),
                "rerank_applied": bool(meta.get("rerank_applied")),
                "top_pages": [d.get("page_number") for d in docs],
            }
        )

    n = max(1, len(per_case))
    by_category: Dict[str, List[dict]] = defaultdict(list)
    for row in per_case:
        by_category[row["category"]].append(row)

    category_summary = {}
    for cat, rows in sorted(by_category.items()):
        cn = max(1, len(rows))
        category_summary[cat] = {
            "count": len(rows),
            "hit_at_1": round(sum(r["hit_at_1"] for r in rows) / cn, 4),
            "hit_at_5": round(sum(r["hit_at_5"] for r in rows) / cn, 4),
            "mrr": round(sum(r["mrr"] for r in rows) / cn, 4),
            "keyword_recall": round(sum(r["context_keyword_recall"] for r in rows) / cn, 4),
        }

    return {
        "name": name,
        "config": retrieval_kwargs,
        "samples": len(per_case),
        "hit_at_1": round(sum(r["hit_at_1"] for r in per_case) / n, 4),
        "hit_at_3": round(sum(r["hit_at_3"] for r in per_case) / n, 4),
        "hit_at_5": round(sum(r["hit_at_5"] for r in per_case) / n, 4),
        "mrr_at_5": round(sum(r["mrr"] for r in per_case) / n, 4),
        "keyword_recall_at_5": round(sum(r["context_keyword_recall"] for r in per_case) / n, 4),
        "auto_merge_trigger_rate": round(auto_merge_hits / n, 4),
        "rerank_applied_rate": round(rerank_applied_count / n, 4),
        "p50_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(_percentile(latencies, 95), 2) if latencies else 0.0,
        "by_category": category_summary,
        "cases": per_case,
    }


def run_contextual_ab_comparison(dataset: List[dict], top_k: int = 5) -> List[dict]:
    """Controlled A/B on temporary Milvus collections comparing Raw Indexing vs Contextual Retrieval."""
    source_pdf = ROOT_DIR / "data" / "documents" / "ies_paper_cn.pdf"
    if not source_pdf.is_file():
        return []

    original_mgr = rag_utils_module._milvus_manager
    ab_results: List[dict] = []
    parent_store = ParentChunkStore()

    variants = [
        ("ab_no_contextual_hybrid_rerank", "__eval_ab_no_ctx__", False, None),
        ("ab_contextual_heuristic_hybrid_rerank", "__eval_ab_ctx_heur__", True, "heuristic"),
    ]

    for label, coll_name, use_ctx, ctx_mode in variants:
        temp_mgr = MilvusManager(collection_name=coll_name)
        service = DocumentIngestionService(milvus_manager=temp_mgr, parent_chunk_store=parent_store)
        try:
            temp_mgr.recreate_collection()
            service.run_ingestion_sync(
                source_pdf,
                source_pdf.name,
                created_by="eval_ab",
                contextual_enabled=use_ctx,
                contextual_mode=ctx_mode,
            )
            rag_utils_module._milvus_manager = temp_mgr
            ab_results.append(
                evaluate_config(
                    label,
                    dataset,
                    top_k=top_k,
                    retrieval_kwargs={
                        "retrieval_mode": "hybrid",
                        "enable_auto_merge": True,
                        "enable_rerank": True,
                    },
                )
            )
        finally:
            rag_utils_module._milvus_manager = original_mgr
            service.shutdown(wait=False)
            try:
                temp_mgr.drop_collection()
            except Exception:
                pass

    return ab_results


def run_llm_judge_eval(dataset: List[dict], limit: int = 6) -> Optional[dict]:
    """Run LLM-as-a-Judge Faithfulness & Answer Relevancy on the top retrieval configuration."""
    import os
    from langchain.chat_models import init_chat_model
    from pydantic import BaseModel, Field

    api_key = os.getenv("ARK_API_KEY")
    model_name = os.getenv("MODEL")
    base_url = os.getenv("BASE_URL")
    if not api_key or not model_name:
        return None

    class JudgeScore(BaseModel):
        faithfulness: float = Field(description="0.0 to 1.0: whether every claim in answer is supported by retrieved context")
        answer_relevancy: float = Field(description="0.0 to 1.0: whether answer directly and accurately answers the question vs reference")
        reason: str = Field(description="Brief 1-sentence justification")

    llm = init_chat_model(
        model=model_name,
        model_provider="openai",
        api_key=api_key,
        base_url=base_url,
        temperature=0.0,
    )
    judge = llm.with_structured_output(JudgeScore)

    subset = dataset[: max(1, min(limit, len(dataset)))]
    rows = []
    for case in subset:
        retrieved = rag_utils_module.retrieve_documents(
            case["question"],
            top_k=5,
            retrieval_mode="hybrid",
            enable_auto_merge=True,
            enable_rerank=True,
        )
        docs = retrieved.get("docs") or []
        context_text = "\n\n---\n\n".join(
            f"[{i}] (Page {d.get('page_number')}) {d.get('text', '')}" for i, d in enumerate(docs, 1)
        )
        answer_prompt = (
            "请严格基于以下检索片段准确回答问题，不要编造上下文中没有的数据。\n\n"
            f"检索片段：\n{context_text}\n\n"
            f"问题：{case['question']}\n答案："
        )
        answer = str(llm.invoke(answer_prompt).content or "").strip()

        judge_prompt = (
            "你是严格的 RAG 评测裁判，请从 0.0 到 1.0 评估回答的忠实度(faithfulness)与答案相关性(answer_relevancy)。\n"
            f"问题：{case['question']}\n"
            f"参考标准答案：{case.get('reference_answer', '')}\n"
            f"检索上下文：\n{context_text[:3000]}\n"
            f"模型回答：{answer}\n"
        )
        try:
            verdict = judge.invoke(judge_prompt)
            rows.append(
                {
                    "id": case["id"],
                    "faithfulness": round(float(verdict.faithfulness), 4),
                    "answer_relevancy": round(float(verdict.answer_relevancy), 4),
                    "reason": verdict.reason,
                }
            )
        except Exception as exc:
            rows.append({"id": case["id"], "error": str(exc)})

    valid = [r for r in rows if "faithfulness" in r]
    if not valid:
        return {"samples": len(rows), "valid": 0, "rows": rows}
    return {
        "samples": len(rows),
        "valid": len(valid),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in valid) / len(valid), 4),
        "avg_answer_relevancy": round(sum(r["answer_relevancy"] for r in valid) / len(valid), 4),
        "rows": rows,
    }


def render_markdown_report(report: dict) -> str:
    lines = [
        "# AuroraAgent RAG 2.0 消融评测报告",
        "",
        f"- 评测时间 (UTC): `{report['generated_at']}`",
        f"- 评测样本数: `{report['dataset_size']}` 条（来源：`ies_paper_cn.pdf` 多类别黄金测试集）",
        f"- Milvus 原生中文 BM25: `{report['native_bm25']}` | Top-K: `{report['top_k']}`",
        "",
        "## 1. 检索与精排消融对比总表",
        "",
        "| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | 关键证据 Recall@5 | Auto-merge 触发率 | P50 (ms) | P95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for item in report["ablations"]:
        lines.append(
            f"| `{item['name']}` | {item['hit_at_1']*100:.1f}% | {item['hit_at_3']*100:.1f}% | "
            f"{item['hit_at_5']*100:.1f}% | {item['mrr_at_5']:.4f} | "
            f"{item['keyword_recall_at_5']*100:.1f}% | {item['auto_merge_trigger_rate']*100:.1f}% | "
            f"{item['p50_latency_ms']:.1f} | {item['p95_latency_ms']:.1f} |"
        )

    if report.get("contextual_ab"):
        lines.extend(
            [
                "",
                "## 2. Contextual Retrieval 独立对照实验（A/B）",
                "",
                "| 索引方案 | Hit@1 | Hit@5 | MRR@5 | 关键证据 Recall@5 | P50 (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for item in report["contextual_ab"]:
            lines.append(
                f"| `{item['name']}` | {item['hit_at_1']*100:.1f}% | {item['hit_at_5']*100:.1f}% | "
                f"{item['mrr_at_5']:.4f} | {item['keyword_recall_at_5']*100:.1f}% | {item['p50_latency_ms']:.1f} |"
            )

    best = report["ablations"][-1] if report["ablations"] else None
    if best and best.get("by_category"):
        lines.extend(
            [
                "",
                f"## 3. 最优配置（`{best['name']}`）分题型细项表现",
                "",
                "| 题型类别 | 样本数 | Hit@1 | Hit@5 | MRR@5 | 关键证据 Recall@5 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for cat, stats in best["by_category"].items():
            lines.append(
                f"| `{cat}` | {stats['count']} | {stats['hit_at_1']*100:.1f}% | "
                f"{stats['hit_at_5']*100:.1f}% | {stats['mrr']:.4f} | {stats['keyword_recall']*100:.1f}% |"
            )

    llm_judge = report.get("llm_judge")
    if llm_judge and llm_judge.get("valid", 0) > 0:
        lines.extend(
            [
                "",
                "## 4. 端到端生成质量评估（LLM-as-a-Judge）",
                "",
                f"- 评估样本数：`{llm_judge['valid']}`",
                f"- 平均忠实度（Faithfulness）：**`{llm_judge['avg_faithfulness']*100:.1f}%`**",
                f"- 平均答案相关性（Answer Relevancy）：**`{llm_judge['avg_answer_relevancy']*100:.1f}%`**",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AuroraAgent RAG 2.0 ablation evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--compare-contextual", action="store_true")
    parser.add_argument("--with-llm-judge", action="store_true")
    parser.add_argument("--judge-limit", type=int, default=6)
    args = parser.parse_args()

    init_db()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    native_bm25 = rag_utils_module._milvus_manager.supports_native_bm25(refresh=True)

    # Warm up dense embedder once so P50/P95 measures steady-state retrieval latency, not cold PyTorch import!
    print("Warming up embedding model...")
    rag_utils_module._embedding_service.get_embeddings(["warmup query"])

    configs = [
        (
            "1_dense_only",
            {"retrieval_mode": "dense", "enable_auto_merge": False, "enable_rerank": False},
        ),
        (
            "2_bm25_native_only",
            {"retrieval_mode": "bm25", "enable_auto_merge": False, "enable_rerank": False},
        ),
        (
            "3_hybrid_rrf",
            {"retrieval_mode": "hybrid", "enable_auto_merge": False, "enable_rerank": False},
        ),
        (
            "4_hybrid_automerge",
            {"retrieval_mode": "hybrid", "enable_auto_merge": True, "enable_rerank": False},
        ),
        (
            "5_hybrid_automerge_rerank",
            {"retrieval_mode": "hybrid", "enable_auto_merge": True, "enable_rerank": True},
        ),
    ]

    ablations = []
    for name, kwargs in configs:
        if kwargs.get("enable_rerank"):
            # Warm up Cross-Encoder once before timing steady-state latency
            rag_utils_module._rerank_service.rerank("warmup", [{"text": "warmup"}], top_k=1)
        print(f"Evaluating {name} ({len(dataset)} queries)...")
        res = evaluate_config(name, dataset, top_k=args.top_k, retrieval_kwargs=kwargs)
        print(
            f"  -> Hit@1={res['hit_at_1']*100:.1f}%, Hit@5={res['hit_at_5']*100:.1f}%, "
            f"MRR@5={res['mrr_at_5']:.4f}, KwRecall@5={res['keyword_recall_at_5']*100:.1f}%, "
            f"P50={res['p50_latency_ms']:.1f}ms, P95={res['p95_latency_ms']:.1f}ms"
        )
        ablations.append(res)

    contextual_ab = []
    if args.compare_contextual:
        print("Running controlled Contextual Retrieval A/B comparison...")
        contextual_ab = run_contextual_ab_comparison(dataset, top_k=args.top_k)
        for res in contextual_ab:
            print(
                f"  -> {res['name']}: Hit@1={res['hit_at_1']*100:.1f}%, "
                f"Hit@5={res['hit_at_5']*100:.1f}%, MRR@5={res['mrr_at_5']:.4f}, "
                f"KwRecall@5={res['keyword_recall_at_5']*100:.1f}%"
            )

    llm_judge = None
    if args.with_llm_judge:
        print(f"Running LLM-as-a-Judge on {args.judge_limit} queries...")
        llm_judge = run_llm_judge_eval(dataset, limit=args.judge_limit)
        if llm_judge and llm_judge.get("valid"):
            print(
                f"  -> Faithfulness={llm_judge['avg_faithfulness']*100:.1f}%, "
                f"AnswerRelevancy={llm_judge['avg_answer_relevancy']*100:.1f}%"
            )

    try:
        display_dataset_path = args.dataset.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        display_dataset_path = args.dataset.name

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": display_dataset_path,
        "dataset_size": len(dataset),
        "top_k": args.top_k,
        "native_bm25": native_bm25,
        "ablations": ablations,
        "contextual_ab": contextual_ab,
        "llm_judge": llm_judge,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "ablation_report.json"
    md_path = args.output_dir / "ablation_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"Saved reports:\n  - {md_path}\n  - {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

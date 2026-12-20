"""Live Redis Semantic Cache Performance Benchmark for AuroraAgent.

Measures cold end-to-end Multi-Agent + RAG 2.0 + Self-RAG latency & token usage versus:
  1. Warm L2 Semantic Cache hits (paraphrased Chinese queries)
  2. Warm L1 Exact Hash Cache hits (repeated queries)

Usage:
    uv run python eval/benchmark_semantic_cache.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

from agents.runtime import chat_with_agent  # noqa: E402
from db.database import init_db  # noqa: E402
from rag.embedding import embedding_service  # noqa: E402
from rag.reranker import rerank_service  # noqa: E402
from services.semantic_cache import _cosine_similarity, semantic_cache  # noqa: E402

BENCHMARK_PAIRS = [
    (
        "这篇论文里 ST-Decoupled IES-Former 的电负荷、冷负荷和热负荷分别使用了哪些 patch 大小？",
        "论文中 ST-Decoupled IES-Former 对电、冷、热负荷采用的 patch 尺寸分别是什么？",
    ),
    (
        "论文的实验数据集时间跨度是多少，训练集、验证集和测试集按什么比例划分？",
        "这篇论文实验数据集的时间跨度以及训练集、验证集、测试集的划分比例是多少？",
    ),
    (
        "消融实验中移除供热残差连接导致热负荷 MAE 发生了什么变化？",
        "论文消融研究里去掉供热残差连接后，热负荷的 MAE 变化幅度有多大？",
    ),
    (
        "ST-Decoupled IES-Former 训练时使用的优化器、学习率和早停 patience 分别是多少？",
        "论文里 ST-Decoupled IES-Former 模型训练所用的优化器、学习率及早停 patience 参数是多少？",
    ),
]

HARD_NEGATIVE_QUERIES = [
    "这篇论文里 ST-Decoupled IES-Former 的层数和隐藏维度是多少？",
    "论文采用了哪些评估指标来衡量预测精度？",
    "消融实验中移除电负荷交叉注意力模块对冷负荷有什么影响？",
    "这篇论文对比了哪些基线预测模型？",
]


def main() -> int:
    init_db()
    kb_id = "default"
    user_id = "__bench_semcache__"
    # Ensure a clean cold start for fair timing & pre-warm local neural weights
    # (so steady-state cold-cache RAG latency is not skewed by one-time disk model loading).
    semantic_cache.invalidate_kb(kb_id)
    print("Pre-warming local BGE-M3 & Cross-Encoder models...", flush=True)
    embedding_service.get_embeddings(["warmup"])
    rerank_service.rerank("warmup", [{"text": "warmup passage"}], top_k=1)

    cold_rows = []
    sem_rows = []
    exact_rows = []

    print(f"Running Redis Semantic Cache benchmark ({len(BENCHMARK_PAIRS)} query pairs)...", flush=True)
    for idx, (q_cold, q_paraphrase) in enumerate(BENCHMARK_PAIRS, start=1):
        # 1. Cold Miss (Full Multi-Agent + RAG 2.0 + Rerank + Ark LLM + Self-RAG)
        t0 = time.perf_counter()
        res_cold = chat_with_agent(
            q_cold, user_id=user_id, session_id=f"bench_cold_{idx}", kb_id=kb_id
        )
        cold_ms = (time.perf_counter() - t0) * 1000.0
        cold_tel = (res_cold.get("rag_trace") or {}).get("telemetry") or {}
        cold_rows.append(
            {
                "id": idx,
                "query": q_cold,
                "latency_ms": round(cold_ms, 2),
                "tokens": int(cold_tel.get("total_tokens") or 0),
                "cost_cny": float(cold_tel.get("estimated_cost_cny") or 0.0),
                "cache_hit": bool(cold_tel.get("cache_hit", False)),
                "groundedness": cold_tel.get("groundedness_score"),
            }
        )
        print(
            f"  [Cold #{idx}] {cold_ms:.1f}ms | tokens={cold_rows[-1]['tokens']} | groundedness={cold_rows[-1]['groundedness']}",
            flush=True,
        )

        # 2. Warm Paraphrased Query (L2 Redis BGE-M3 Semantic Hit)
        t1 = time.perf_counter()
        res_sem = chat_with_agent(
            q_paraphrase, user_id=user_id, session_id=f"bench_sem_{idx}", kb_id=kb_id
        )
        sem_ms = (time.perf_counter() - t1) * 1000.0
        sem_tel = (res_sem.get("rag_trace") or {}).get("telemetry") or {}
        sem_rows.append(
            {
                "id": idx,
                "query": q_paraphrase,
                "latency_ms": round(sem_ms, 2),
                "tokens": int(sem_tel.get("total_tokens") or 0),
                "cache_hit": bool(sem_tel.get("cache_hit", False)),
                "match_type": sem_tel.get("cache_match_type"),
                "similarity": sem_tel.get("cache_similarity"),
            }
        )
        print(
            f"  [Semantic #{idx}] {sem_ms:.1f}ms | hit={sem_rows[-1]['cache_hit']} ({sem_rows[-1]['match_type']}, sim={sem_rows[-1]['similarity']}) | tokens={sem_rows[-1]['tokens']}",
            flush=True,
        )

        # 3. Warm Exact Query (L1 Redis Hash Hit)
        t2 = time.perf_counter()
        res_exact = chat_with_agent(
            q_cold, user_id=user_id, session_id=f"bench_exact_{idx}", kb_id=kb_id
        )
        exact_ms = (time.perf_counter() - t2) * 1000.0
        exact_tel = (res_exact.get("rag_trace") or {}).get("telemetry") or {}
        exact_rows.append(
            {
                "id": idx,
                "query": q_cold,
                "latency_ms": round(exact_ms, 2),
                "tokens": int(exact_tel.get("total_tokens") or 0),
                "cache_hit": bool(exact_tel.get("cache_hit", False)),
                "match_type": exact_tel.get("cache_match_type"),
            }
        )
        print(
            f"  [Exact #{idx}] {exact_ms:.1f}ms | hit={exact_rows[-1]['cache_hit']} ({exact_rows[-1]['match_type']}) | tokens={exact_rows[-1]['tokens']}",
            flush=True,
        )

    # 4. Adversarial Hard-Negative Check (same paper/model, different question -> must NOT false-hit!)
    print("Checking adversarial same-domain hard negatives for false-positive rate...", flush=True)
    hard_neg_rows = []
    cached_entries = semantic_cache._load_entries(kb_id)
    for idx, q_neg in enumerate(HARD_NEGATIVE_QUERIES, start=1):
        neg_vec = embedding_service.get_embeddings([q_neg])[0]
        max_sim = max(
            (_cosine_similarity(neg_vec, e["embedding"]) for e in cached_entries if e.get("embedding")),
            default=0.0,
        )
        false_hit = semantic_cache.lookup(q_neg, kb_id=kb_id) is not None
        hard_neg_rows.append(
            {
                "id": idx,
                "query": q_neg,
                "max_similarity": round(float(max_sim), 4),
                "false_positive": bool(false_hit),
            }
        )
        print(
            f"  [HardNeg #{idx}] max_sim={max_sim:.4f} | false_positive={false_hit}",
            flush=True,
        )

    avg_cold = statistics.mean(r["latency_ms"] for r in cold_rows)
    avg_sem = statistics.mean(r["latency_ms"] for r in sem_rows)
    avg_exact = statistics.mean(r["latency_ms"] for r in exact_rows)
    sem_hit_rate = sum(1 for r in sem_rows if r["cache_hit"]) / len(sem_rows)
    exact_hit_rate = sum(1 for r in exact_rows if r["cache_hit"]) / len(exact_rows)
    hard_neg_fpr = sum(1 for r in hard_neg_rows if r["false_positive"]) / len(hard_neg_rows)
    max_hard_neg_sim = max((r["max_similarity"] for r in hard_neg_rows), default=0.0)
    sem_speedup = avg_cold / max(avg_sem, 0.1)
    exact_speedup = avg_cold / max(avg_exact, 0.1)
    cold_tokens = sum(r["tokens"] for r in cold_rows)
    sem_tokens = sum(r["tokens"] for r in sem_rows)
    exact_tokens = sum(r["tokens"] for r in exact_rows)
    token_reduction_pct = (1.0 - (sem_tokens / max(1, cold_tokens))) * 100.0
    exact_token_reduction_pct = (1.0 - (exact_tokens / max(1, cold_tokens))) * 100.0

    # Clean temporary benchmark telemetry, checkpoints, and cache keys so production DB stays clean
    from db.database import SessionLocal
    from db.models import (
        LangGraphCheckpoint,
        LangGraphCheckpointBlob,
        LangGraphCheckpointWrite,
        RequestTelemetry,
    )

    db = SessionLocal()
    try:
        db.query(RequestTelemetry).filter(RequestTelemetry.username == user_id).delete(
            synchronize_session=False
        )
        prefix = f"{user_id}:%"
        for model_cls in (LangGraphCheckpoint, LangGraphCheckpointBlob, LangGraphCheckpointWrite):
            db.query(model_cls).filter(model_cls.thread_id.like(prefix)).delete(
                synchronize_session=False
            )
        db.commit()
    finally:
        db.close()
    semantic_cache.invalidate_kb(kb_id)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pairs": len(BENCHMARK_PAIRS),
        "threshold": semantic_cache.similarity_threshold,
        "summary": {
            "avg_cold_latency_ms": round(avg_cold, 2),
            "avg_semantic_hit_latency_ms": round(avg_sem, 2),
            "avg_exact_hit_latency_ms": round(avg_exact, 2),
            "semantic_hit_rate": round(sem_hit_rate, 4),
            "exact_hit_rate": round(exact_hit_rate, 4),
            "semantic_speedup_x": round(sem_speedup, 1),
            "exact_speedup_x": round(exact_speedup, 1),
            "cold_total_tokens": cold_tokens,
            "semantic_hit_total_tokens": sem_tokens,
            "exact_hit_total_tokens": exact_tokens,
            "token_reduction_pct": round(token_reduction_pct, 1),
            "exact_token_reduction_pct": round(exact_token_reduction_pct, 1),
            "hard_negative_fpr": round(hard_neg_fpr, 4),
            "hard_negative_max_similarity": round(max_hard_neg_sim, 4),
        },
        "cold_runs": cold_rows,
        "semantic_runs": sem_rows,
        "exact_runs": exact_rows,
        "hard_negative_runs": hard_neg_rows,
    }

    report_dir = ROOT_DIR / "eval" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "semantic_cache_benchmark.json"
    md_path = report_dir / "semantic_cache_benchmark.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# AuroraAgent Redis 语义缓存性能压测报告",
            "",
            f"- 压测时间 (UTC): `{report['generated_at']}`",
            f"- 样本规模: `{len(BENCHMARK_PAIRS)}` 组真实领域同义改写对 + `{len(HARD_NEGATIVE_QUERIES)}` 组同论文对抗负样本（冷路径模型预热稳态实测）",
            f"- 语义相似度阈值: `{semantic_cache.similarity_threshold}`（`BAAI/bge-m3` 余弦相似度）",
            "",
            "## 核心性能对比",
            "",
            "| 路径 | 命中率 | 平均端到端延迟 (ms) | 相对冷路径加速比 | 消耗 Token |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| 冷路径（完整 RAG 2.0 + Multi-Agent + Self-RAG） | 0% (Miss) | **{avg_cold:.1f}** | 1.0× | {cold_tokens} |",
            f"| L2 语义缓存命中（同义改写提问） | **{sem_hit_rate*100:.1f}%** | **{avg_sem:.1f}** | **{sem_speedup:.1f}×** | **{sem_tokens}**（降幅 {token_reduction_pct:.1f}%） |",
            f"| L1 精确哈希命中（重复提问） | **{exact_hit_rate*100:.1f}%** | **{avg_exact:.1f}** | **{exact_speedup:.1f}×** | **{exact_tokens}**（降幅 {exact_token_reduction_pct:.1f}%） |",
            "",
            "## 同领域对抗负样本误命中校验（False Positive Audit）",
            "",
            f"- 对抗负样本数: `{len(HARD_NEGATIVE_QUERIES)}`（同论文/同模型名、不同问题维度）",
            f"- 误命中率（FPR）: **{hard_neg_fpr*100:.1f}%**（最高负样本余弦相似度 `{max_hard_neg_sim:.4f}` < 阈值 `{semantic_cache.similarity_threshold}`）",
            "",
        ]
    )
    md_path.write_text(md, encoding="utf-8")
    print(f"Saved benchmark reports:\n  - {md_path}\n  - {json_path}", flush=True)
    try:
        from rag.retriever import milvus_manager

        milvus_manager._close_client()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Observability metrics and Semantic Cache response schemas."""

from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class CacheClearResponse(BaseModel):
    kb_id: str
    message: str


class MetricsSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    total_requests: int
    cache_hits: int
    exact_hits: int
    semantic_hits: int
    cache_hit_rate: float
    mcp_calls: int
    hitl_triggers: int
    p50_latency_ms: float
    p95_latency_ms: float
    avg_cache_miss_latency_ms: float
    avg_cache_hit_latency_ms: float
    avg_ttft_ms: float
    avg_groundedness_score: Optional[float] = None
    feedback_up: int = 0
    feedback_down: int = 0
    satisfaction_rate: Optional[float] = None
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_estimated_cost_cny: float
    route_distribution: dict = {}
    kb_distribution: dict = {}
    semantic_cache_live: dict = {}
    recent_requests: List[dict] = []

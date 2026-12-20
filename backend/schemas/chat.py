"""Chat, streaming trace, citation, session, and feedback schemas."""

from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default_session"
    kb_id: Optional[str] = "default"
    require_approval: Optional[bool] = False
    deep_research: Optional[bool] = False


class ChatResumeRequest(BaseModel):
    session_id: str
    approved: bool = True
    note: Optional[str] = ""


class CitationSource(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    source_type: str
    title: str
    filename: Optional[str] = ""
    page_number: Optional[str | int] = None
    url: Optional[str] = ""
    excerpt: Optional[str] = ""
    context_prefix: Optional[str] = ""
    rerank_score: Optional[float] = None
    rrf_rank: Optional[int] = None
    chunk_id: Optional[str] = ""
    merged_from_children: Optional[bool] = None


class CitationVerification(BaseModel):
    supported: bool
    groundedness_score: float
    cited_indices: List[int] = []
    invalid_citations: List[int] = []
    citation_count: int = 0
    total_sources: int = 0
    unsupported_claims: List[str] = []
    verdict: str = ""


class RetrievedChunk(BaseModel):
    filename: str
    page_number: Optional[str | int] = None
    text: Optional[str] = None
    context_prefix: Optional[str] = None
    score: Optional[float] = None
    rrf_rank: Optional[int] = None
    rerank_score: Optional[float] = None
    merged_from_children: Optional[bool] = None
    merged_child_count: Optional[int] = None


class RagTrace(BaseModel):
    model_config = ConfigDict(extra="allow")

    tool_used: bool
    tool_name: str
    query: Optional[str] = None
    expanded_query: Optional[str] = None
    step_back_question: Optional[str] = None
    step_back_answer: Optional[str] = None
    expansion_type: Optional[str] = None
    hypothetical_doc: Optional[str] = None
    retrieval_stage: Optional[str] = None
    grade_score: Optional[str] = None
    grade_route: Optional[str] = None
    grade_error: Optional[str] = None
    rewrite_needed: Optional[bool] = None
    rewrite_strategy: Optional[str] = None
    rewrite_query: Optional[str] = None
    rerank_enabled: Optional[bool] = None
    rerank_applied: Optional[bool] = None
    rerank_provider: Optional[str] = None
    rerank_model: Optional[str] = None
    rerank_endpoint: Optional[str] = None
    rerank_error: Optional[str] = None
    rerank_latency_ms: Optional[float] = None
    retrieval_mode: Optional[str] = None
    native_bm25: Optional[bool] = None
    contextual_chunks_count: Optional[int] = None
    retrieval_latency_ms: Optional[float] = None
    candidate_k: Optional[int] = None
    leaf_retrieve_level: Optional[int] = None
    auto_merge_enabled: Optional[bool] = None
    auto_merge_applied: Optional[bool] = None
    auto_merge_threshold: Optional[int] = None
    auto_merge_replaced_chunks: Optional[int] = None
    auto_merge_steps: Optional[int] = None
    retrieved_chunks: Optional[List[RetrievedChunk]] = None
    initial_retrieved_chunks: Optional[List[RetrievedChunk]] = None
    expanded_retrieved_chunks: Optional[List[RetrievedChunk]] = None
    agent_architecture: Optional[str] = None
    route: Optional[str] = None
    route_reason: Optional[str] = None
    mcp_used: Optional[bool] = None
    mcp_server: Optional[str] = None
    mcp_tool: Optional[str] = None
    mcp_latency_ms: Optional[float] = None
    hitl_triggered: Optional[bool] = None
    hitl_approved: Optional[bool] = None
    deep_research: Optional[bool] = None
    research_strategy: Optional[str] = None
    research_rounds: Optional[int] = None
    parallel_task_count: Optional[int] = None
    research_plan: Optional[List[dict]] = None
    reflection_notes: Optional[List[str]] = None
    kb_sources_count: Optional[int] = None
    web_sources_count: Optional[int] = None
    kb_id: Optional[str] = None
    cache_hit: Optional[bool] = None
    cache_match_type: Optional[str] = None
    cache_similarity: Optional[float] = None
    stage_timings_ms: Optional[dict] = None
    telemetry: Optional[dict] = None
    citations: Optional[List[CitationSource]] = None
    verification: Optional[CitationVerification] = None


class ChatResponse(BaseModel):
    response: str
    rag_trace: Optional[RagTrace] = None
    hitl_interrupt: Optional[dict] = None


class MessageInfo(BaseModel):
    type: str
    content: str
    timestamp: str
    rag_trace: Optional[RagTrace] = None


class SessionMessagesResponse(BaseModel):
    messages: List[MessageInfo]


class SessionInfo(BaseModel):
    session_id: str
    title: str = ""
    updated_at: str
    message_count: int


class SessionRenameRequest(BaseModel):
    title: str


class SessionRenameResponse(BaseModel):
    session_id: str
    title: str
    message: str


class FeedbackRequest(BaseModel):
    request_id: str
    rating: int  # 1 (thumbs up) or -1 (thumbs down)
    comment: Optional[str] = ""


class FeedbackResponse(BaseModel):
    request_id: str
    rating: int
    message: str


class SessionListResponse(BaseModel):
    sessions: List[SessionInfo]


class SessionDeleteResponse(BaseModel):
    session_id: str
    message: str

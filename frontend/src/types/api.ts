export interface UserInfo {
  username: string;
  role: 'user' | 'admin' | string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  username: string;
  role: string;
}

export interface SessionInfo {
  session_id: string;
  title?: string;
  updated_at: string;
  message_count: number;
}

export interface AttachmentMeta {
  filename: string;
  content_type?: string;
  summary?: string;
}

export interface RagStep {
  icon?: string;
  label: string;
  detail?: string;
}

export interface CitationSource {
  id: number;
  source_type: string;
  title: string;
  filename?: string;
  page_number?: number | string | null;
  url?: string;
  excerpt?: string;
  context_prefix?: string;
  rerank_score?: number | null;
  rrf_rank?: number | null;
  chunk_id?: string;
  merged_from_children?: boolean | null;
}

export interface CitationVerification {
  supported: boolean;
  groundedness_score: number;
  cited_indices?: number[];
  invalid_citations?: number[];
  citation_count: number;
  total_sources: number;
  unsupported_claims?: string[];
  verdict?: string;
}

export interface RetrievedChunk {
  filename: string;
  page_number?: number | string | null;
  text?: string;
  context_prefix?: string;
  score?: number | null;
  rrf_rank?: number | null;
  rerank_score?: number | null;
  chunk_id?: string;
  merged_from_children?: boolean | null;
  merged_child_count?: number | null;
}

export interface TelemetryPayload {
  request_id?: string;
  kb_id?: string;
  route?: string;
  cache_hit?: boolean;
  cache_match_type?: string;
  cache_similarity?: number | null;
  mcp_used?: boolean;
  hitl_triggered?: boolean;
  groundedness_score?: number | null;
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  estimated_cost_cny?: number;
  ttft_ms?: number | null;
  total_latency_ms?: number;
  stage_timings_ms?: Record<string, number>;
}

export interface RagTrace {
  tool_used?: boolean;
  tool_name?: string;
  tool_sequence?: string[];
  tool_steps?: RagStep[];
  tool_calls?: Array<{
    name: string;
    input_summary?: string;
    output_summary?: string;
    url?: string;
  }>;
  query?: string;
  expanded_query?: string;
  step_back_question?: string;
  step_back_answer?: string;
  expansion_type?: string;
  hypothetical_doc?: string;
  retrieval_stage?: string;
  grade_score?: string;
  grade_route?: string;
  rewrite_needed?: boolean | null;
  rewrite_strategy?: string;
  rewrite_query?: string;
  rerank_enabled?: boolean | null;
  rerank_applied?: boolean | null;
  rerank_provider?: string | null;
  rerank_model?: string | null;
  rerank_error?: string | null;
  rerank_latency_ms?: number | null;
  retrieval_mode?: string | null;
  native_bm25?: boolean | null;
  contextual_chunks_count?: number | null;
  retrieval_latency_ms?: number | null;
  candidate_k?: number | null;
  leaf_retrieve_level?: number | null;
  auto_merge_enabled?: boolean | null;
  auto_merge_applied?: boolean | null;
  auto_merge_threshold?: number | null;
  auto_merge_replaced_chunks?: number | null;
  auto_merge_steps?: number | null;
  retrieved_chunks?: RetrievedChunk[];
  initial_retrieved_chunks?: RetrievedChunk[];
  expanded_retrieved_chunks?: RetrievedChunk[];
  web_search_query?: string;
  web_results?: Array<{ title?: string; url?: string; snippet?: string }>;
  news_query?: string;
  news_country?: string;
  news_category?: string;
  news_results?: Array<{
    title?: string;
    source?: string;
    published_at?: string;
    url?: string;
    snippet?: string;
  }>;
  webpage_url?: string;
  route?: string;
  route_reason?: string;
  mcp_used?: boolean;
  mcp_server?: string;
  mcp_tool?: string;
  mcp_latency_ms?: number;
  hitl_triggered?: boolean;
  hitl_approved?: boolean;
  deep_research?: boolean;
  research_strategy?: string;
  research_rounds?: number;
  parallel_task_count?: number;
  research_plan?: Array<{
    task_id: string;
    source: string;
    query: string;
    rationale?: string;
    round?: number;
  }>;
  reflection_notes?: string[];
  kb_sources_count?: number;
  web_sources_count?: number;
  kb_id?: string;
  cache_hit?: boolean;
  cache_match_type?: string;
  cache_similarity?: number | null;
  telemetry?: TelemetryPayload;
  citations?: CitationSource[];
  verification?: CitationVerification;
}

export interface HitlInterruptPayload {
  title?: string;
  action: string;
  summary: string;
  target_url?: string;
  mcp_server?: string;
}

export interface ChatMessageItem {
  id: string;
  text: string;
  isUser: boolean;
  timestamp?: string;
  isThinking?: boolean;
  attachments?: AttachmentMeta[];
  ragTrace?: RagTrace | null;
  ragSteps?: RagStep[];
  hitlInterrupt?: HitlInterruptPayload | null;
  hitlResolved?: boolean;
  userRating?: -1 | 1 | null;
}

export interface KnowledgeBaseInfo {
  kb_id: string;
  name: string;
  description: string;
  owner_username: string;
  is_public: boolean;
  document_count: number;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentInfo {
  filename: string;
  file_type: string;
  chunk_count: number;
  uploaded_at?: string | null;
}

export interface IngestionJobInfo {
  job_id: string;
  kb_id: string;
  filename: string;
  file_hash: string;
  file_size: number;
  status: string;
  progress: number;
  stage_message: string;
  leaf_chunks: number;
  parent_chunks: number;
  contextual_enabled: boolean;
  error_message?: string | null;
  created_by: string;
  created_at: string;
  updated_at: string;
  completed_at?: string | null;
}

export interface MCPServerStatus {
  name: string;
  description: string;
  transport: string;
  enabled: boolean;
  status: string;
  latency_ms?: number | null;
  tool_count: number;
  tools: Array<{ name: string; description: string }>;
  resources: Array<{ uri: string; name?: string }>;
  error?: string | null;
}

export interface RecentTelemetryRecord {
  request_id: string;
  username: string;
  session_id: string;
  kb_id: string;
  route: string;
  cache_hit: boolean;
  cache_match_type: string;
  cache_similarity?: number | null;
  mcp_used: boolean;
  hitl_triggered: boolean;
  groundedness_score?: number | null;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  estimated_cost_cny: number;
  ttft_ms?: number | null;
  total_latency_ms: number;
  stage_timings_ms: Record<string, number>;
  query_preview: string;
  user_rating?: number | null;
  feedback_comment?: string | null;
  created_at: string;
}

export interface MetricsSummaryResponse {
  total_requests: number;
  cache_hits: number;
  exact_hits: number;
  semantic_hits: number;
  cache_hit_rate: number;
  mcp_calls: number;
  hitl_triggers: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  avg_cache_miss_latency_ms: number;
  avg_cache_hit_latency_ms: number;
  avg_ttft_ms: number;
  avg_groundedness_score?: number | null;
  feedback_up: number;
  feedback_down: number;
  satisfaction_rate?: number | null;
  total_input_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
  total_estimated_cost_cny: number;
  route_distribution: Record<string, number>;
  kb_distribution: Record<string, number>;
  semantic_cache_live: Record<string, unknown>;
  recent_requests: RecentTelemetryRecord[];
}

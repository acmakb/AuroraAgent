# AuroraAgent 系统能力与架构说明

## 1. 项目定位

**AuroraAgent** 是一个面向生产级标准构建的全栈 **Multi-Agent、并行 Deep Research 与 Agentic RAG 2.0 智能工作台**，技术栈涵盖：

- **后端编排**：FastAPI、LangGraph（显式 Multi-Agent 状态机 + `Send` API 并行扇出 + PostgreSQL Checkpointer + HITL）、官方 Model Context Protocol（`mcp 2.4+`）
- **检索与存储**：Milvus 2.5（原生中文 BM25 + `BAAI/bge-m3` 稠密向量混合检索）、PostgreSQL 15、Redis 7（语义缓存 + 分布式限流 + Cache-Aside）
- **现代化前端**：Vue 3 + Vite + TypeScript（明暗双主题、KaTeX 公式、Mermaid 纯 SVG、右侧原文溯源抽屉、Chart.js 监控看板）
- **工程化交付**：多阶段 `Dockerfile`、Docker Compose 全栈编排、GitHub Actions CI、75 项自动化回归测试与可复现量化评测脚本

---

## 2. 核心架构模块

### 2.1 显式 LangGraph Multi-Agent 与并行 Deep Research（`backend/agents/multi_agent.py` + `routing.py`）
- **Supervisor 意图路由（`intent_router`）**：启发式零延迟预路由 + 结构化 LLM 路由，分发至 6 条专职通道：
  1. `knowledge_base`：RAG 2.0 本地知识库专家子图
  2. `deep_research`：跨源并行深度研究（LangGraph `Send` API）
  3. `web_research`：联网搜索 / 新闻头条 / 网页正文读取（经 HITL 审批门控 + MCP 2.4 网关）
  4. `weather`：实时天气查询（MCP 2.4）
  5. `attachment_analyst`：多附件内容分析
  6. `direct_chat`：通用问答、编程与推导
- **LangGraph `Send` 并行深度研究与反思循环**：
  - `deep_research_planner` 将复杂问题拆解为 2–3 条互补子任务（本地 KB + MCP 公网），并发扇出至多个 `research_worker`；
  - 通过带每轮重置哨兵的 Fan-in Reducer 汇总后，由 `deep_research_reflector` 评估覆盖度，发现缺口自动触发第 2 轮并行补检；
  - `deep_research_aggregator` 跨源去重并统一编号 `[1..N]`，交由 `synthesize` 生成带结构化对比表的流式报告。
- **PostgreSQL Checkpointer + HITL 人工审批（`backend/agents/checkpointer.py`）**：持久化图状态至 PostgreSQL，触发 `interrupt()` 后支持跨服务重启经 `POST /chat/resume`（`Command(resume=...)`）恢复执行。
- **Self-RAG 引用与忠实度核验**：结合忽略代码块的确定性引用越界审计 + 按来源公平预算分配的 LLM 忠实度核验，输出 `groundedness_score` 与核验结论。

### 2.2 Agentic RAG 2.0 检索与异步入库管线（`backend/rag/`）
- **三级分块 + Contextual Retrieval**：[document_loader.py](backend/rag/document_loader.py) 支持 PDF / Word / Excel / Markdown / TXT 切分 L1/L2/L3 滑动窗口，[contextual_enrichment.py](backend/rag/contextual_enrichment.py) 为 L3 叶子块注入文档与章节定位前缀。
- **混合检索 → Auto-merging → 原问题 Cross-Encoder 精排**：[milvus_client.py](backend/rag/milvus_client.py) + [retriever.py](backend/rag/retriever.py) + [reranker.py](backend/rag/reranker.py) 实现 Milvus 2.5 原生中文 BM25 + BGE-M3 RRF 混合召回、全候选池父块合并、Jina / 本地 `mmarco-mMiniLMv2-L12-H384-v1` 自动降级精排；18 题黄金测试集消融实测 **Hit@1 `66.7% → 88.9%`、MRR@5 `0.7917 → 0.9167`**。
- **异步文档入库（`backend/rag/ingestion.py`）**：后台线程池处理文档入库，支持 SHA-256 校验、按 `kb_id:filename` 加锁、实时进度轮询及服务重启僵尸任务自动恢复。

### 2.3 MCP 2.4 工具与资源服务化（`backend/mcp_integration/`）
- **服务端（`backend/mcp_integration/server.py`）**：基于官方 `mcp.server.mcpserver.MCPServer` 暴露 `web_search`（Tavily）、`latest_news`（NewsAPI）、`read_webpage`（Firecrawl + SSRF 校验）、`get_weather`（高德）、`kb_search` 与资源 `aurora://kb/stats`。
- **客户端网关（`backend/mcp_integration/gateway.py`）**：从 [mcp_servers.json](mcp_servers.json) 动态发现并经 `stdio` JSON-RPC 调度，支持管理端 `GET /mcp/servers` 实时探测。

### 2.4 多租户 Multi-KB、Redis 语义缓存与全链路可观测性（`backend/services/`）
- **Multi-KB 租户隔离（`backend/services/kb_service.py`）**：普通用户可创建私有知识库并在私有库内上传/删除文档；管理员管理全局公开共享库；Milvus 检索过滤、PostgreSQL 父块主键与缓存均按 `kb_id` 隔离，删库时级联清理。
- **Redis 两级语义缓存（`backend/services/semantic_cache.py`）**：L1 归一化哈希 + L2 BGE-M3 余弦匹配（阈值 `0.85`，同论文对抗负样本实测 **FPR 0.0%**，L2 `41.7×` / L1 `308.8×` 加速），多 Worker 统计通过 Redis Hash 原子共享，文档变更自动非阻塞 `SCAN` 失效。
- **可观测性与反馈闭环（`backend/services/telemetry.py`）**：持久化每个请求的节点耗时瀑布、`TTFT`、Token 与估算成本、Self-RAG 忠实度及用户 👍/👎 满意度反馈。

### 2.5 安全、并发与运维治理（`backend/core/` + `backend/api/` + `backend/db/`）
- `ContextVar` 请求级隔离消除多用户并发 SSE 串流；增量消息持久化（`backend/agents/storage.py`）+ 单条聚合 SQL 消除历史 trace 覆盖与 N+1 查询。
- 严格安全防护：文件名清洗与路径边界、Milvus 参数化过滤、SSRF 防护、CORS 白名单、无 `'unsafe-eval'` 严格 CSP（`script-src 'self'`）、DOMPurify + KaTeX `trust: false` 防 XSS。
- 分布式 Redis ZSET 滑动窗口限流（[rate_limit.py](backend/core/rate_limit.py)）与 `/healthz` + `/readyz` 探针（[health.py](backend/api/health.py)）。

---

## 3. 现代化前端工作台（`frontend/`）

基于 **Vue 3 + Vite + TypeScript** 分层模块化构建（编译产物挂载于后端 `frontend/dist`）：

- `src/App.vue` + `src/composables/`（`useAuth` / `useChatWorkspace` / `useTheme` / `useToast` / `useConfirm`）：极简根壳层与可复用响应式状态逻辑
- `src/api/`（`client` / `sse` / `auth` / `chat` / `kb` / `metrics` / `index`）：按业务域拆分的类型化 API 客户端与 SSE 流式解析器
- `src/views/ChatView.vue` & `src/components/chat/`（`ChatMessageItem` / `SourceDrawer`）：对话工作台、快捷引导卡、智能吸底滚动、拖拽/粘贴附件、Deep Research 与 HITL 开关、消息操作栏与右侧原文溯源抽屉
- `src/views/KnowledgeBaseView.vue`：Multi-KB 管理、拖拽上传与异步入库进度条、MCP 2.4 探测器
- `src/views/MetricsView.vue`：6 项 KPI 卡片、Chart.js 路由分布与延迟对比图表、耗时瀑布列表
- `src/components/layout/SidebarNav.vue` & `src/components/common/`：自动命名历史会话、实时搜索、内联重命名、明暗双主题切换与全局 Toast / 确认弹窗
- `src/utils/markdown.ts` & `src/styles/`（`tokens` / `base` / `layout` / `chat` / `markdown` / `pages`）：Marked + 18 语言按需 Highlight.js + KaTeX 数学公式 + DOMPurify 净化 + Mermaid 纯 SVG 渲染与模块化双主题设计系统

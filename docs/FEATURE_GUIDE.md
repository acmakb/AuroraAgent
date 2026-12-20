# AuroraAgent 功能与技术实现文档

本文档系统介绍 **AuroraAgent** 实现了哪些核心功能，以及每项功能在后端（FastAPI + LangGraph + MCP 2.4 + Milvus 2.5 + PostgreSQL + Redis）与前端（Vue 3 + Vite + TypeScript）中的具体工程实现方式，便于开发维护、架构评审与二次扩展。

---

## 目录

1. [功能全景矩阵](#1-功能全景矩阵)
2. [显式 LangGraph Multi-Agent 对话编排与并发隔离](#2-显式-langgraph-multi-agent-对话编排与并发隔离)
3. [并行多专家 Deep Research（LangGraph `Send` + 反思循环）](#3-并行多专家-deep-researchlanggraph-send--反思循环)
4. [Agentic RAG 2.0 检索引擎与异步文档入库流水线](#4-agentic-rag-20-检索引擎与异步文档入库流水线)
5. [MCP 2.4 工具服务化与动态能力发现](#5-mcp-24-工具服务化与动态能力发现)
6. [PostgreSQL 持久化 Checkpointer 与 HITL 人工审批门控](#6-postgresql-持久化-checkpointer-与-hitl-人工审批门控)
7. [Multi-KB 多租户知识库隔离与 RBAC 权限管理](#7-multi-kb-多租户知识库隔离与-rbac-权限管理)
8. [Redis 两级语义缓存（Semantic Cache）](#8-redis-两级语义缓存semantic-cache)
9. [增量会话存储、无损滚动摘要与多轮附件上下文工程](#9-增量会话存储无损滚动摘要与多轮附件上下文工程)
10. [全链路可观测性、耗时瀑布与反馈闭环](#10-全链路可观测性耗时瀑布与反馈闭环)
11. [安全治理、分布式限流与生产运维体系](#11-安全治理分布式限流与生产运维体系)
12. [Vue 3 + Vite + TypeScript 现代化前端工作台](#12-vue-3--vite--typescript-现代化前端工作台)
13. [数据存储与 Schema 总览](#13-数据存储与-schema-总览)

---

## 1. 功能全景矩阵

| 功能域 | 用户侧可见能力 | 核心实现技术 | 关键代码模块 |
| :--- | :--- | :--- | :--- |
| **多智能体对话编排** | 6 路自动意图分发、SSE 逐字流式输出、实时思考步骤、中断/重生成/编辑重发 | LangGraph 显式状态机 + `ContextVar` 请求级隔离 | `backend/agents/multi_agent.py`、`routing.py`、`runtime.py`、`tools.py` |
| **并行 Deep Research** | 跨源（本地 KB + 公网）并发研究、缺口反思二轮补检、结构化对比表 | LangGraph `Send` 动态扇出 + 带重置哨兵 Fan-in Reducer | `backend/agents/multi_agent.py`、`routing.py` |
| **Agentic RAG 2.0** | 多格式入库、高精度问答、`[1][2]` 原文页码溯源、Self-RAG 忠实度核验 | 三级分块 + Contextual Retrieval + Milvus 2.5 中文 BM25 + BGE-M3 RRF + 先合并后精排 | `backend/rag/*` |
| **异步文档入库** | 拖拽上传即返回、实时进度条轮询、重启自愈不卡死 | 后台线程池 + SHA-256 校验 + 文件级锁 + `IngestionJob` 状态机 | `backend/rag/ingestion.py`、`backend/api/documents.py` |
| **MCP 2.4 工具生态** | 联网搜索、新闻头条、网页深读、天气查询、管理端实时探测工具 Schema | 官方 `mcp 2.4` `MCPServer` + `stdio` JSON-RPC 网关 + 降级兜底 | `backend/mcp_integration/server.py`、`gateway.py` |
| **HITL 人工审批** | 高风险外部操作挂起弹出审批卡，批准/拒绝断点续传，跨重启不丢状态 | `SQLAlchemyCheckpointSaver` + `interrupt()` + `Command(resume=...)` | `backend/agents/checkpointer.py`、`backend/api/chat.py` |
| **Multi-KB 多租户** | 公开共享库 + 普通用户私有库隔离、私有库自由上传删除、删库级联清理 | RBAC 校验 + Milvus 参数化 `kb_id` 过滤 + PG 命名空间主键 | `backend/services/kb_service.py`、`backend/api/knowledge_bases.py` |
| **Redis 语义缓存** | 重复/同义提问毫秒级响应（零 Token）、文档变更自动失效、多进程共享统计 | L1 精确哈希 + L2 BGE-M3 余弦匹配（0.85）+ 非阻塞 `SCAN` + Redis Hash | `backend/services/semantic_cache.py` |
| **会话与附件工程** | 自动命名/搜索/重命名会话、历史 trace 完整保留、多附件拖拽/粘贴分析 | 增量 `append_turn` + 单 SQL 聚合 + 滚窗摘要 + 历史附件按需裁剪 | `backend/agents/storage.py`、`attachments.py` |
| **可观测性与反馈** | 回复级耗时瀑布条、6 项 KPI、Chart.js 路由/延迟图、👍/👎 满意度统计 | `RequestTelemetry` 落库 + 分位数统计 + 真实 Token/成本核算 | `backend/services/telemetry.py`、`frontend/src/views/MetricsView.vue` |
| **安全与生产运维** | 防 XSS/SSRF/注入/路径遍历、防刷限流、容器化健康探针与 CI 门禁 | 严格 CSP + DOMPurify + Redis ZSET 限流 + `/healthz` & `/readyz` | `backend/core/*`、`backend/api/health.py`、`Dockerfile` |
| **现代化 Web 工作台** | 明暗双主题、KaTeX 公式、Mermaid 纯 SVG、代码高亮复制、右侧溯源抽屉 | Vue 3 + Vite + TS 分层架构、零公网 CDN 依赖 | `frontend/src/*` |

---

## 2. 显式 LangGraph Multi-Agent 对话编排与并发隔离

### 2.1 实现了什么功能
- **自动意图识别与专家路由**：用户输入问题后，系统自动判断应走本地知识库问答、跨源深度研究、联网搜索/新闻/网页深读、实时天气、聊天附件分析，还是直接对话。
- **全过程透明流式体验**：前端通过 SSE 实时接收思考步骤（如「路由决策」「正在检索知识库」「Self-RAG 引用核验完成」）、正文逐字流式内容与完整结构化 `rag_trace`。
- **交互控制与高并发隔离**：支持随时点击停止生成（`AbortController`）、重新生成、编辑历史提问重发；多用户并发流式对话时，彼此的检索步骤、工具计数与引用 trace 严格隔离，绝不串流。

### 2.2 怎么实现的

#### （1）显式多智能体状态图
核心位于 [multi_agent.py](../backend/agents/multi_agent.py) 与 [routing.py](../backend/agents/routing.py)，替代传统黑盒单 ReAct 循环：

```mermaid
flowchart TD
    START([用户输入]) --> ROUTER["intent_router<br/>启发式零延迟预路由 + 结构化 LLM 路由"]
    ROUTER -->|knowledge_base| KB["knowledge_expert<br/>RAG 2.0 检索/评分/重写子图"]
    ROUTER -->|deep_research| DR["deep_research_planner<br/>LangGraph Send 并行深度研究"]
    ROUTER -->|web_research| WEB["web_research_expert<br/>HITL 审批 + MCP 2.4 联网/新闻/网页"]
    ROUTER -->|weather| WTH["weather_expert<br/>MCP 2.4 实时天气"]
    ROUTER -->|attachment_analyst| ATT["attachment_analyst<br/>多附件编号证据整理"]
    ROUTER -->|direct_chat| DIRECT["direct_chat<br/>通用推理与对话"]

    KB --> SYN["synthesize<br/>流式合成回答 + 内联 [1][2] 引用"]
    DR --> SYN
    WEB --> SYN
    WTH --> SYN
    ATT --> SYN
    DIRECT --> SYN

    SYN --> VERIFY["citation_verifier<br/>确定性边界审计 + Self-RAG 忠实度核验"]
    VERIFY --> END([SSE 输出 Trace + 增量落库 + 遥测记录])
```

- **两段式路由**：先由 `_heuristic_route()` 匹配显式信号（例如开启了 `deep_research`、包含 URL、附件、天气/新闻/知识库高频词），零延迟命中常见场景；其余复杂查询交由 `router_llm.with_structured_output(RouteDecision)` 输出强类型决策。
- **SSE 协议设计**（[chat.py](../backend/api/chat.py) & [sse.ts](../frontend/src/api/sse.ts)）：后端统一推送 `data: <JSON>\n\n` 事件，包含 `rag_step`（实时节点进度）、`content`（正文增量 token）、`hitl_interrupt`（人工审批挂起）、`trace`（完整引用/核验/遥测包）、`error` 与 `[DONE]`。

#### （2）`ContextVar` 请求级并发隔离
核心位于 [tools.py](../backend/agents/tools.py) 与 [runtime.py](../backend/agents/runtime.py)：
- 为每一次流式对话创建独立的 `TurnExecutionContext`，并通过 Python 标准库 `contextvars.ContextVar` 绑定到当前协程上下文。
- `TurnExecutionContext` 持有该请求专属的 `asyncio.Queue`（用于跨工作线程安全投递 `rag_step`）、工具调用次数防循环计数器以及逐步累积的 `rag_trace` 合并器。
- 当客户端通过 `AbortController` 提前断开连接时，生成器在 `finally` 中安全取消后台 worker 任务，避免跨任务重置 `ContextVar` 报错。

---

## 3. 并行多专家 Deep Research（LangGraph `Send` + 反思循环）

### 3.1 实现了什么功能
- 用户开启顶栏**「深度研究」**开关，或提出需要跨源对比的复杂问题（如“对比本地论文方法与 2026 年最新时间序列 SOTA”）时自动启用。
- 自动将复杂问题拆解为 2–4 个互补子任务，**并发执行**本地知识库检索与 MCP 联网搜索；收集首轮证据后自动反思覆盖度，发现缺口时触发 **Round 2 精准并行补检**，最终去重重编号 `[1..N]` 并输出结构化交叉对比报告。
- 与 HITL 审批门控协同：若开启「人工审批门控」且用户拒绝联网，系统不会报错，而是自动降级为仅执行本地知识库子任务。

### 3.2 怎么实现的
核心位于 [multi_agent.py](../backend/agents/multi_agent.py) 与 [routing.py](../backend/agents/routing.py)：

```mermaid
flowchart LR
    P["deep_research_planner<br/>输出 ResearchPlan (2~4 子任务)"] --> FANOUT{"LangGraph Send()<br/>动态并行扇出"}
    FANOUT --> W1["research_worker (kb)<br/>RAG 2.0 检索"]
    FANOUT --> W2["research_worker (web)<br/>MCP 联网搜索"]
    FANOUT --> W3["research_worker (kb/web)<br/>补充视角"]
    W1 --> REDUCER["Fan-in Reducer<br/>带 RESET 哨兵状态汇聚"]
    W2 --> REDUCER
    W3 --> REDUCER
    REDUCER --> REF["deep_research_reflector<br/>输出 ReflectionDecision<br/>(sufficient + coverage_score + followup_tasks)"]
    REF -->|"sufficient=False 且 rounds < 2"| FANOUT
    REF -->|"sufficient=True 或达到轮次上限"| AGG["deep_research_aggregator<br/>跨源去重 & 统一编号 [1..N]"]
    AGG --> SYN["synthesize -> citation_verifier"]
```

- **真正的并行扇出**：条件边 `_dispatch_research_workers` 返回 `list[Send("research_worker", payload)]`，LangGraph 运行时在线程池中并发调度多个 `research_worker`，每个 worker 独立执行 RAG 2.0 检索或 MCP `web_search` 并实时回传步骤。
- **跨轮状态防泄漏（RESET 哨兵 Reducer）**：因为持久化 Checkpointer 会跨轮保留同一 `thread_id` 的状态，若 `research_findings` 仅做列表追加会导致第二轮新提问混入第一轮旧证据。系统定义了自定义 Reducer `_merge_research_findings`，每轮在 Planner 节点先写入 `{"__reset__": True}` 哨兵清空上轮残留，再安全合并本轮多分支并发结果。
- **前端可视化呈现**：在 [ChatMessageItem.vue](../frontend/src/components/chat/ChatMessageItem.vue) 中渲染「并行深度研究」徽章，展示研究轮数、并发任务数、本地/公网来源数，并可展开查看研究计划与反思笔记。

---

## 4. Agentic RAG 2.0 检索引擎与异步文档入库流水线

### 4.1 实现了什么功能
- **多格式文档解析入库**：支持 `.pdf`、`.doc`、`.docx`、`.xls`、`.xlsx`、`.md`、`.markdown`、`.txt`。
- **异步非阻塞入库与进度追踪**：上传文档立即返回 `job_id` 与文件 SHA-256 哈希，前端轮询展示百分比进度条与阶段说明，服务异常重启后自动清理僵尸任务。
- **高精度混合检索与父块还原**：兼顾中文术语/数值/超参的精确字面匹配与跨表述语义召回，并自动聚合相邻碎片还原完整段落上下文。
- **自适应查询重写与 Self-RAG 引用核验**：初次检索相关性不足时自动重写查询二次召回；回答生成后自动做引用越界检查与忠实度打分（`groundedness_score`），前端支持点击正文 `[1][2]` 直接高亮查看原文与页码。

### 4.2 怎么实现的

#### （1）三级滑动窗口分块 + Anthropic Contextual Retrieval
- **三级分块**（[document_loader.py](../backend/rag/document_loader.py)）：使用针对中英文标点优化的 `RecursiveCharacterTextSplitter`，将每页切分为三层树状结构：
  - **L1（根父块）**：`1200` 字符 / 重叠 `240` 字符
  - **L2（中父块）**：`600` 字符 / 重叠 `120` 字符
  - **L3（叶子检索块）**：`300` 字符 / 重叠 `60` 字符
  - 分块 ID 采用 `{kb_id}::{filename}::p{page}::l{level}::{idx}` 命名空间，确保不同知识库上传同名文件永不冲突。
- **上下文前缀增强**（[contextual_enrichment.py](../backend/rag/contextual_enrichment.py)）：入库时仅为 L3 叶子块生成定位上下文前缀 `context_prefix`（支持 `llm` / `heuristic` / `auto` 模式，LLM 异常时自动平滑降级到启发式摘要），拼接为 `indexed_text = context_prefix + "\n" + text` 用于向量化与 BM25 建索引，同时保留纯净原始 `text` 用于前台展示与引用。
- **分级存储**：L3 叶子块存入 **Milvus 2.5**；L1 / L2 父块存入 **PostgreSQL `parent_chunks` 表 + Redis 缓存**（[parent_chunk_store.py](../backend/rag/parent_chunk_store.py)）。

#### （2）检索 → 先合并 → 再基于原问题精排（RAG 2.0 正确管道）
核心位于 [retriever.py](../backend/rag/retriever.py)、[milvus_client.py](../backend/rag/milvus_client.py)、[embedding.py](../backend/rag/embedding.py)、[reranker.py](../backend/rag/reranker.py)：

1. **双路混合召回**：
   - **稠密向量**：本地线程安全懒加载 `BAAI/bge-m3`（1024 维，首次使用时才初始化模型权重，不拖慢启动）。
   - **原生中文 BM25**：利用 Milvus 2.5 服务端内置 `FunctionType.BM25` + `chinese`（Jieba）分析器对 `indexed_text` 自动生成稀疏向量并维护分布式 IDF。
   - **融合排序**：通过 `AnnSearchRequest` + `RRFRanker` 在 Milvus 服务端完成倒数排名融合，同时携带参数化 `kb_id` 租户过滤。
2. **全候选池 Auto-merging（先合并）**：当同一父块下命中 ≥ `AUTO_MERGE_THRESHOLD`（默认 2）个兄弟叶子块时，从 `ParentChunkStore` 回捞更完整的 L2/L1 父块并聚合子块最高分，避免截断丢上下文。
3. **多引擎精排（再精排）**：通过 `RerankService`（`auto` 模式优先调用 Jina Rerank API，无 Key 或网络异常时自动降级到本地多语言 Cross-Encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`）对合并后的候选池打分，并**始终使用用户原始问题 `rerank_query`**（解决 HyDE 用假设文档精排导致偏题的经典问题），最终严格按 `rerank_score` 排序截断。

#### （3）LangGraph 自适应查询重写与 Self-RAG 核验
- **相关性门控与重写**（[pipeline.py](../backend/rag/pipeline.py)）：初检后经 `grade_documents` 节点评估；若相关性不足，按问题类型自动选择 `step_back`（抽离上位概念）、`hyde`（生成假设性答案文档）或 `complex`（重写拆分）执行二次召回，并在二次召回阶段仍以原问题精排。
- **双阶段引用核验**（[routing.py](../backend/agents/routing.py) & [multi_agent.py](../backend/agents/multi_agent.py)）：
  - **第一阶段（确定性审计）**：剥离 Markdown 代码块与行内代码（避免误判 `arr[1]`），正则提取正文全部 `[n]` 标号，精准检出越界幻觉引用。
  - **第二阶段（LLM 忠实度打分）**：按来源公平分配上下文预算，由 `verifier_llm.with_structured_output(GroundednessAudit)` 评估 `supported`、`groundedness_score` 与 `unsupported_claims`。

#### （4）异步文档入库流水线与量化消融闭环
- **后台线程池**（[ingestion.py](../backend/rag/ingestion.py)）：使用 `ThreadPoolExecutor`（默认 2 worker）配合 `kb_id:filename` 细粒度线程锁防止同名文件并发写冲突；全流程按 `queued → parsing(15%) → enriching(40%) → indexing_parents(60%) → indexing_vectors(80%) → completed(100%)` 持续写入 `ingestion_jobs` 表；入库完成后自动失效对应 `kb_id` 的语义缓存。
- **启动僵尸自愈**：FastAPI `lifespan`（[app.py](../backend/app.py)）启动时调用 `recover_stale_jobs()`，自动将异常崩溃遗留的中间态任务标为 `failed (interrupted_by_server_restart)`。
- **量化消融实测**（[eval/run_ablation.py](../eval/run_ablation.py) 18 题黄金集）：纯稠密检索 Hit@1 `66.7%` / MRR@5 `0.7917` → Hybrid + Auto-merging + Rerank 提升至 **Hit@1 `88.9%`（+22.2%）/ MRR@5 `0.9167`（+0.1250）**。

---

## 5. MCP 2.4 工具服务化与动态能力发现

### 5.1 实现了什么功能
- 将外部工具能力通过标准 **Model Context Protocol（MCP 2.4+）** 解耦为独立工具服务端，默认提供 5 个工具与 1 个统计资源：
  - `web_search`（Tavily 联网搜索）
  - `latest_news`（NewsAPI 实时新闻头条）
  - `read_webpage`（Firecrawl 网页正文 Markdown 抽取 + SSRF 校验）
  - `get_weather`（高德实时天气）
  - `kb_search`（RAG 2.0 知识库检索）
  - 资源：`aurora://kb/stats`（知识库统计信息）
- 管理员可在知识库页面的「MCP 2.4 工具服务生态」面板中点击**「实时探测」**，查看已连接服务器、传输协议、探测延迟、暴露工具列表与资源 URI；同时任何兼容 MCP 的外部客户端（如 Claude Desktop、Cursor）均可直接挂载使用本服务端。

### 5.2 怎么实现的
- **独立服务端**（[server.py](../backend/mcp_integration/server.py)）：基于官方 `mcp.server.mcpserver.MCPServer` 注册工具与资源，支持 `stdio`（默认）与 `streamable-http` 传输模式。目录命名为 `mcp_integration` 以避免与 PyPI 的 `mcp` 包重名遮蔽。
- **客户端动态网关**（[gateway.py](../backend/mcp_integration/gateway.py)）：读取项目根目录 [mcp_servers.json](../mcp_servers.json) 配置，按需拉起 `stdio` 子进程建立 MCP `ClientSession`，执行 `initialize → list_tools → list_resources → call_tool` 标准 JSON-RPC 流程并缓存能力清单；当外部 MCP 进程暂不可用时，Multi-Agent 自动平滑降级至内置兼容实现，保证主链路高可用。
- **路由接口**（[mcp.py](../backend/api/mcp.py)）：提供 `GET /mcp/servers?refresh=true|false` 供前端按需刷新探测。

---

## 6. PostgreSQL 持久化 Checkpointer 与 HITL 人工审批门控

### 6.1 实现了什么功能
- 当智能体即将执行高风险或外部敏感操作（如抓取外部网页 URL、或在前端顶栏开启「人工审批门控」后准备联网搜索）时，执行流自动暂停，在聊天气泡内弹出**人工审批卡片**（展示动作类型、目标 URL、摘要说明）。
- 用户点击「批准继续」后继续执行外部工具并流式回答；点击「拒绝」后跳过外部调用，直接基于本地已有知识回复。
- 即使暂停期间后端容器重启，状态仍完好保存在 PostgreSQL 中，审批后可无损断点续传。

### 6.2 怎么实现的
- **持久化 Checkpointer**（[checkpointer.py](../backend/agents/checkpointer.py)）：继承 LangGraph `BaseCheckpointSaver`，将图快照序列化写入 PostgreSQL 三张表：`langgraph_checkpoints`、`langgraph_checkpoint_blobs`、`langgraph_checkpoint_writes`，并实现异步接口 `aget_tuple` / `aput` / `aput_writes`。
- **中断与恢复流程**：
  1. 专家节点检测到满足 HITL 条件时，调用 LangGraph 原生 `interrupt(payload)` 挂起当前图线程（`thread_id = f"{user_id}:{session_id}"`），由 [runtime.py](../backend/agents/runtime.py) 捕获中断并通过 SSE 下发 `hitl_interrupt` 事件（此时不写入残缺的历史消息）。
  2. 用户提交决策后，前端调用 `POST /chat/resume`（[chat.py](../backend/api/chat.py)），后端仅允许恢复当前登录用户自己的 `user_id:session_id` 线程，防止跨用户越权恢复。
  3. Orchestrator 以 `Command(resume={"approved": ..., "note": ...})` 从 PostgreSQL 加载完整断点继续执行至终态，再统一完成增量消息落库与遥测记录。

---

## 7. Multi-KB 多租户知识库隔离与 RBAC 权限管理

### 7.1 实现了什么功能
- **公开库与私有库并存**：系统内置 `default` 默认公开知识库（仅管理员可增删文档）；普通用户可自由创建自己的**私有知识库**，在私有库中上传/删除文档并在对话顶栏下拉切换使用，彼此严格隔离不可见。
- **管理员全局治理**：管理员可创建公开/私有知识库、管理任意知识库及清空语义缓存。
- **删库一键级联清理**：删除知识库时自动同步清理元数据、Milvus 向量、PostgreSQL 父块与对应 Redis 语义缓存，不留孤儿数据。

### 7.2 怎么实现的
核心位于 [kb_service.py](../backend/services/kb_service.py) 与 [knowledge_bases.py](../backend/api/knowledge_bases.py)：
- **RBAC 权限守卫**：所有对话、文档列表、上传、删除、入库任务查询均统一经过 `kb_service.assert_kb_access(kb_id, current_user, require_write=...)` 校验；无权访问他人私有库或普通用户写默认库时直接返回 `HTTP 403`。
- **存储层多租户隔离**：
  - **Milvus**：所有向量写入携带 `kb_id` 字段，检索/查询/删除统一使用参数化过滤表达式 `kb_id == {kb_id}`（并兼容早期动态字段集合）。
  - **PostgreSQL**：`parent_chunks`、`ingestion_jobs`、`request_telemetry` 均带索引化的 `kb_id` 列，且父块主键含 `kb_id::` 前缀。
  - **上传目录**：默认库存放于 `UPLOAD_DIR`，其余库隔离至 `UPLOAD_DIR/{kb_id}/` 并做严格路径边界约束。

---

## 8. Redis 两级语义缓存（Semantic Cache）

### 8.1 实现了什么功能
- 当用户提出与近期已验证回答完全一致或语义高度等价的改写提问时，跳过耗时的 RAG 检索、LLM 推理与核验环节，直接毫秒级返回缓存答案与原始引用溯源（Token 消耗降为 `0`），并在回复卡片标注绿色的「缓存命中（L1/L2 + 相似度）」标识。
- 知识库文档发生上传、覆盖或删除时，自动失效该知识库关联缓存；管理员也可在监控看板一键手动清空缓存。

### 8.2 怎么实现的
核心位于 [semantic_cache.py](../backend/services/semantic_cache.py)：

```mermaid
flowchart LR
    Q["用户提问 + kb_id"] --> GUARD{"安全前置拦截<br/>含实时词/多轮指代/URL/附件?"}
    GUARD -->|是| MISS["跳过缓存 -> 正常 Multi-Agent"]
    GUARD -->|否| L1["L1 归一化精确哈希查询<br/>semcache:exact:{kb_id}:{sha256}"]
    L1 -->|命中 ~13ms| HIT["0 Token 直接流式返回"]
    L1 -->|未命中| L2["L2 BGE-M3 向量余弦匹配<br/>semcache:entries:{kb_id} (阈值 >= 0.85)"]
    L2 -->|命中 ~98ms| HIT
    L2 -->|未命中| COLD["冷路径执行 Multi-Agent + Self-RAG"]
    COLD --> WRITE{"route == knowledge_base 且<br/>Self-RAG 核验通过?"}
    WRITE -->|是| STORE["双写 L1 + L2 (TTL 3600s)<br/>最多保留 200 条/KB"]
    WRITE -->|否| SKIP["不写缓存（防幻觉/时效污染）"]
```

- **四重防误命中防线**：
  1. **租户命名空间隔离**：L1/L2 Key 均强绑定 `kb_id`，绝不跨库串命中。
  2. **时效与指代过滤**：内置 `_VOLATILE_HINTS`（天气、新闻、股价、今天等）和 `_COREFERENCE_HINTS`（它、刚才、上面等）拦截规则，多轮对话中的指代句直接跳过缓存。
  3. **质量门控入库**：仅允许 `route == "knowledge_base"` 且通过 Self-RAG 核验（`supported == True`）的回答写入缓存，防止错误答案被缓存放大。
  4. **精准非阻塞失效 + 多 Worker 统计**：文档变更时使用 Redis `SCAN` 渐进删除 `semcache:*:{kb_id}*`，不阻塞主线程；命中率与节省 Token/延迟统计通过 Redis Hash `HINCRBY` / `HINCRBYFLOAT` 原子递增，支持多 Uvicorn Worker 共享全局计数。
- **实测压测表现**（[eval/benchmark_semantic_cache.py](../eval/benchmark_semantic_cache.py)）：冷路径均值 `4096.6ms` → **L2 语义命中 `98.2ms`（41.7× 加速）**、**L1 精确命中 `13.3ms`（308.8× 加速）**，同论文对抗负样本误命中率 **FPR = 0.0%**。

---

## 9. 增量会话存储、无损滚动摘要与多轮附件上下文工程

### 9.1 实现了什么功能
- **历史会话全生命周期管理**：自动以首条有效提问命名会话；侧边栏支持实时关键字搜索、内联重命名与确认删除；点击任意历史会话完整还原每条消息的原始时间戳、附件标签与 `rag_trace`（含引用、瀑布与核验结果）。
- **超长对话不爆上下文**：多轮长对话自动在后台压缩早期上下文给模型参考，但用户界面与数据库中的完整历史记录一字不丢。
- **聊天多附件分析**：支持拖拽、粘贴或点击选择最多 6 个附件（代码、日志、Markdown、CSV、JSON、PDF、Word、Excel）随提问发送，多轮追问时自动按需裁剪旧附件。

### 9.2 怎么实现的
- **增量持久化与单 SQL 列表**（[storage.py](../backend/agents/storage.py)）：
  - 每轮对话调用 `append_turn()` 仅向 `chat_messages` 表增量 `INSERT` 两条新记录（human + ai），彻底保留历史行主键、时间戳与 `rag_trace`；配合 Redis Cache-Aside 加速读性能。
  - `list_session_infos()` 通过单条 `ChatSession LEFT OUTER JOIN ChatMessage ... GROUP BY` 聚合查询一次拿到全部会话及其消息条数，彻底根除 N+1 SQL 问题。
- **无损滚动摘要**（[runtime.py](../backend/agents/runtime.py)）：当未摘要消息数超过 `MAX_UNSUMMARIZED_MESSAGES`（默认 12）时，仅将最早一批消息提炼成摘要存入 `chat_sessions.metadata_json`，供构造模型输入时作为 `SystemMessage` 注入，绝不删除 `chat_messages` 原始记录。
- **动态附件上下文裁剪**（[attachments.py](../backend/agents/attachments.py)）：首轮完整抽取并结构化打包附件文本；后续轮次发送给模型前，由 `compact_historical_attachment_message()` 根据当前提问关键词对历史大附件做相关性评分——无关轮次直接折叠为极简文件占位符（节省 >90% Token），相关轮次则按字符预算精准摘录命中片段。

---

## 10. 全链路可观测性、耗时瀑布与反馈闭环

### 10.1 实现了什么功能
- **消息级耗时瀑布**：每条 AI 回复下方展示端到端耗时、首字延迟（TTFT）、Token 用量、估算成本及五彩分段耗时瀑布条。
- **独立可观测监控看板**：展示 6 项核心 KPI（总请求数、语义缓存命中率、P50/P95 延迟与均 TTFT、缓存命中 vs 冷路径对比、Self-RAG 忠实度与用户满意度、累计 Token 与估算成本）、Multi-Agent 路由分布环形图、近期请求冷热延迟对比柱状图，以及最近请求耗时瀑布明细。
- **用户反馈闭环**：每条回复支持一键 👍 点赞 / 👎 点踩，实时写入数据库并汇总至监控看板的满意率指标，支撑 Bad-Case 排查。

### 10.2 怎么实现的
- **逐阶段打点采集**（[runtime.py](../backend/agents/runtime.py) & [multi_agent.py](../backend/agents/multi_agent.py)）：利用 `time.perf_counter()` 精确采集 `cache_lookup_ms`、`intent_router_ms`、`specialist_exec_ms`、`synthesize_ms`、`citation_verify_ms` 与首 token 到达时间 `ttft_ms`；优先读取模型原生 `usage_metadata` 的真实 `input_tokens` / `output_tokens`（缺省时使用中英文加权估算兜底），按环境变量单价折算估算人民币成本。
- **聚合与反馈接口**（[telemetry.py](../backend/services/telemetry.py)、[metrics.py](../backend/api/metrics.py)、[sessions.py](../backend/api/sessions.py)）：
  - `GET /metrics/summary`：管理员查看全局聚合，普通用户仅查看自身数据；动态计算线性插值 P50/P95、缓存命中率与满意度。
  - `POST /feedback`：按 `request_id` 校验归属权后更新 `request_telemetry.user_rating` 与 `feedback_comment`。
- **Chart.js 可视化**（[MetricsView.vue](../frontend/src/views/MetricsView.vue)）：按需注册 `DoughnutController` 与 `BarController`，并监听明暗主题切换自动重绘坐标轴与图例配色。

---

## 11. 安全治理、分布式限流与生产运维体系

### 11.1 实现了什么功能
- 覆盖身份认证、文件上传、向量查询、网页抓取、浏览器渲染、接口防刷、容器部署与自动化 CI 的全链路生产级防护。

### 11.2 怎么实现的

| 防护/运维维度 | 具体实现机制 | 核心文件 |
| :--- | :--- | :--- |
| **认证与密码** | JWT HS256 无状态鉴权 + PBKDF2-SHA256 盐值哈希（兼容校验存量 bcrypt）+ 管理员注册邀请码 + `require_admin` RBAC 依赖 | `backend/core/auth.py` |
| **上传安全与防路径遍历** | `sanitize_filename()` 拒绝空字节、控制符、路径分隔符、Windows 保留名、引号与超长文件名；`resolve_confined_path()` 校验 `Path.resolve().is_relative_to()`；流式分块原子写入临时文件并强制大小上限（默认 50MB，超限返回 413 且无残留） | `backend/core/security.py`、`backend/api/deps.py` |
| **防 Milvus 表达式注入** | 全链路抛弃字符串拼接过滤，统一使用 PyMilvus 参数化 `filter="filename == {filename}"` + `filter_params={...}` | `backend/rag/milvus_client.py` |
| **防 SSRF 攻击** | `is_safe_public_url()` 在发起网页抓取前严格校验仅允许 `http/https`、禁止凭据、DNS 解析后拦截回环/私网/链路本地/云元数据（如 `169.254.169.254`）与非全局 IP | `backend/core/security.py`、`backend/mcp_integration/server.py` |
| **防 XSS 与严格 CSP / CORS** | 前端由 Vite 预编译，彻底移除 `unsafe-eval` 与内联脚本（`script-src 'self'`）；所有 Markdown 经 `DOMPurify` 禁用危险标签/属性 + `KaTeX(trust: false)` + fail-closed 转义兜底；CORS 禁止 `*` 与 `allow_credentials=true` 组合；注入 `X-Content-Type-Options` / `X-Frame-Options` / `Referrer-Policy` / `Permissions-Policy` | `backend/app.py`、`frontend/src/utils/markdown.ts` |
| **分布式滑动窗口限流** | 基于 Redis ZSET 滑动窗口（单进程/离线自动降级为线程安全内存 `deque`），默认保护 `/auth/*`（20 次/分/IP）与 `/chat*`（30 次/分/用户），超限返回 `HTTP 429` + `Retry-After` 响应头 | `backend/core/rate_limit.py` |
| **存活与就绪探针** | 无鉴权 `GET /healthz`（轻量存活）与 `GET /readyz`（并发实测 PostgreSQL `SELECT 1`、Redis `PING`、Milvus 集合可用性与毫秒延迟，数据库不可用返回 `503`） | `backend/api/health.py` |
| **全栈容器化与 CI 门禁** | 多阶段 `Dockerfile`（Node 22 构建前端 → Python 3.12 精简镜像 + 非 root `aurora` 用户 + `HEALTHCHECK`）+ `docker compose --profile fullstack` + GitHub Actions CI（Python AST 静态审计 + 75 项 `pytest` + `vue-tsc` + `vite build`） | `Dockerfile`、`docker-compose.yml`、`.github/workflows/ci.yml` |

---

## 12. Vue 3 + Vite + TypeScript 现代化前端工作台

### 12.1 实现了什么功能
- **三视图全功能工作台**：对话工作台（`ChatView`）、多知识库与 MCP 管理台（`KnowledgeBaseView`）、可观测监控看板（`MetricsView`）以及独立登录/注册页（`AuthView`）。
- **学术与工程级富文本呈现**：支持行内/块级 LaTeX 数学公式、Mermaid 流程图/架构图纯 SVG 渲染（跟随明暗主题重绘）、18 种编程语言语法高亮与一键复制代码块。
- **原文溯源抽屉与交互细节**：点击回复内 `[1][2]` 角标自动展开右侧「原文溯源抽屉」并平滑滚动高亮对应知识库完整父块/页码或网页链接；支持智能吸底滚动（上滑阅读历史时不强制拉回底部，出现「回到底部」悬浮按钮）、全局拖拽/粘贴多附件、Light/Dark 双主题持久化、Toast 提示与自定义确认弹窗、移动端侧边抽屉适配。

### 12.2 怎么实现的
- **清晰分层结构**（`frontend/src/`）：
  - [App.vue](../frontend/src/App.vue)：仅 105 行极简根壳层，负责串联视图切换与全局事件。
  - `composables/`：[useAuth.ts](../frontend/src/composables/useAuth.ts)（鉴权与自动恢复登录态）、[useChatWorkspace.ts](../frontend/src/composables/useChatWorkspace.ts)（会话/SSE/HITL/反馈核心状态）、[useTheme.ts](../frontend/src/composables/useTheme.ts)、[useToast.ts](../frontend/src/composables/useToast.ts)、[useConfirm.ts](../frontend/src/composables/useConfirm.ts)。
  - `api/`：[client.ts](../frontend/src/api/client.ts)（统一 JWT Bearer 注入与 `401` 自动登出）、[sse.ts](../frontend/src/api/sse.ts)（流式分帧解析）及 `auth` / `chat` / `kb` / `metrics` 四个业务客户端模块。
  - `views/` & `components/`：页面视图与 `common/`、`layout/`、`chat/` 领域组件完全解耦。
  - `styles/`：拆分为 [tokens.css](../frontend/src/styles/tokens.css)（明暗双主题 CSS 变量）、[base.css](../frontend/src/styles/base.css)、[layout.css](../frontend/src/styles/layout.css)、[chat.css](../frontend/src/styles/chat.css)、[markdown.css](../frontend/src/styles/markdown.css)、[pages.css](../frontend/src/styles/pages.css)，通过 [index.css](../frontend/src/styles/index.css) 顺序聚合。
- **富文本与安全引用渲染管线**（[markdown.ts](../frontend/src/utils/markdown.ts)）：
  1. 提取并占位保护代码块与 LaTeX 公式（避免 Markdown 语法破坏下划线或矩阵换行）；
  2. `KaTeX` 渲染数学公式（强制 `trust: false`），`Marked` + 按需注册的 `highlight.js` 渲染正文与代码块，`mermaid` 代码块转为占位舞台；
  3. 全文经 `DOMPurify.sanitize()` 强清洗并强制所有外链附加 `target="_blank" rel="noopener noreferrer nofollow"`；
  4. 在清洗后的 DOM 文本节点中安全注入 `<button class="cite-badge">` 引用角标（跳过 `code`/`pre`/`a` 内部）；
  5. 挂载后动态懒加载 `mermaid` 渲染纯 SVG 并在切换主题时自动重绘。
- **生产部署零 CDN**：`vite.config.ts` 将 Vue、Markdown/KaTeX、Chart.js、Mermaid 拆分独立 chunk 构建至 `frontend/dist`，由 FastAPI 直接挂载并对 `/assets/*` 启用长期不可变缓存（`max-age=31536000, immutable`），对 `index.html` 强制 `no-cache`。

---

## 13. 数据存储与 Schema 总览

### 13.1 PostgreSQL 核心数据表（[models.py](../backend/db/models.py)）

| 表名 | 用途 | 关键字段 |
| :--- | :--- | :--- |
| `users` | 用户与 RBAC 角色 | `username`（唯一）、`password_hash`、`role`（`user`/`admin`） |
| `chat_sessions` | 会话元信息与滚动摘要 | `(user_id, session_id)` 唯一约束、`metadata_json`（标题/摘要/摘要水位）、`updated_at` |
| `chat_messages` | 增量对话消息明细 | `session_ref_id`、`message_type`（`human`/`ai`）、`content`、`timestamp`、`rag_trace`（JSON） |
| `knowledge_bases` | Multi-KB 租户元数据 | `kb_id`（主键）、`name`、`owner_username`、`is_public` |
| `parent_chunks` | RAG L1/L2 父块 DocStore | `chunk_id`（含 `kb_id::` 前缀主键）、`kb_id`、`filename`、`page_number`、`chunk_level`、`text` |
| `ingestion_jobs` | 异步文档入库任务追踪 | `job_id`、`kb_id`、`filename`、`file_hash`（SHA-256）、`status`、`progress`、`stage_message`、`leaf_chunks`、`parent_chunks` |
| `request_telemetry` | 全链路可观测遥测与反馈 | `request_id`、`kb_id`、`route`、`cache_hit`、`groundedness_score`、`input/output/total_tokens`、`estimated_cost_cny`、`ttft_ms`、`total_latency_ms`、`stage_timings_json`、`user_rating` |
| `langgraph_checkpoints` / `blobs` / `writes` | LangGraph 持久化断点三表 | `thread_id`（`user_id:session_id`）、`checkpoint_ns`、`checkpoint_id`、序列化二进制状态 |

### 13.2 Milvus 2.5 向量集合（[milvus_client.py](../backend/rag/milvus_client.py)）
- 存储所有 **L3 叶子块**：包含 `dense_vector`（`BAAI/bge-m3` 1024 维）、`sparse_vector`（由 `FunctionType.BM25` 基于 `indexed_text` + 中文 Jieba 分析器自动派生）、原始 `text`、`context_prefix`、`kb_id`、`filename`、`page_number`、`chunk_id`、`parent_chunk_id`、`root_chunk_id`。

### 13.3 Redis 7 Key 空间规划
- `session:msgs:{user_id}:{session_id}` / `session:list:{user_id}`：会话消息与列表 Cache-Aside 缓存
- `parent_chunk:{chunk_id}`：L1/L2 父块高速缓存
- `semcache:exact:{kb_id}:{sha256}` / `semcache:entries:{kb_id}` / `semcache:stats:global`：L1 精确缓存、L2 语义缓存池与多 Worker 共享统计 Hash
- `ratelimit:{scope}:{identifier}`：分布式 ZSET 滑动窗口限流桶

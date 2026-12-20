# AuroraAgent

[![AuroraAgent CI](https://github.com/acmakb/AuroraAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/acmakb/AuroraAgent/actions/workflows/ci.yml)

AuroraAgent 是一个基于 **FastAPI + Vue 3 (Vite + TypeScript) + LangChain / LangGraph + MCP 2.4 + Milvus 2.5 + PostgreSQL + Redis** 构建的企业级全栈 **Multi-Agent、并行 Deep Research 与 Agentic RAG 2.0 智能工作台**。

系统涵盖并发安全与零信任防护、三级分块混合检索与量化消融闭环、显式多智能体与 **LangGraph `Send` 并行深度研究**、官方 **MCP 2.4** 工具服务化、PostgreSQL 持久化 Checkpointer 与 HITL 人工审批、Multi-KB 租户隔离、Redis 两级语义缓存及全链路可观测监控看板。

> 详细功能清单与底层工程实现请参阅：[功能与技术实现文档（docs/FEATURE_GUIDE.md）](docs/FEATURE_GUIDE.md)。

---

## 系统全链路架构

```mermaid
flowchart TB
    UI["Vue 3 + Vite + TypeScript 工作台<br/>KaTeX / Mermaid / 原文溯源抽屉 / Chart.js 看板"]
    API["FastAPI 网关 + 严格 CSP / CORS<br/>JWT RBAC · Redis 滑动窗口限流 · /healthz & /readyz"]
    CACHE["Redis 两级语义缓存 (L1 Hash + L2 BGE-M3)<br/>多 Worker 共享 Redis Hash 统计 · KB 变更自动 SCAN 失效"]
    ROUTER["LangGraph Supervisor Router<br/>(ContextVar 隔离 + PostgreSQL Checkpointer)"]

    KB["Knowledge Expert<br/>RAG 2.0: Milvus 2.5 中文 BM25 + BGE-M3 RRF<br/>Auto-merging -> 原问题 Cross-Encoder 精排"]
    DR["Parallel Deep Research (LangGraph Send API)<br/>Planner 拆解 -> Send 并行扇出 KB + MCP Web<br/>-> Reflector 反思缺口 (Round 2) -> 跨源汇聚"]
    WEB["Web / Weather / Attachment Experts<br/>HITL interrupt() 审批 + MCP 2.4 JSON-RPC 网关"]
    SYN["Streaming Synthesize -> Self-RAG 引用核验<br/>确定性边界审计 + 忠实度打分 + 耗时瀑布落库"]

    PG[("PostgreSQL<br/>会话增量表 / 父块 / Checkpoints / Telemetry")]
    MV[("Milvus 2.5<br/>Contextual 叶子向量 + 原生中文 BM25 + Multi-KB 过滤")]
    RD[("Redis 7<br/>语义缓存 / 限流 ZSET / 会话与父块缓存")]

    UI -->|SSE / REST| API
    API --> CACHE
    CACHE -->|Hit 13ms~98ms| UI
    CACHE -->|Miss| ROUTER
    ROUTER --> KB
    ROUTER --> DR
    ROUTER --> WEB
    KB --> SYN
    DR --> SYN
    WEB --> SYN
    SYN -->|SSE Token + Trace| UI
    KB <--> MV
    DR <--> MV
    DR <--> WEB
    SYN --> PG
    API <--> RD
```

---

## 核心特性

### 1. Agentic RAG 2.0 知识库检索工作流（LangGraph + Milvus 2.5）
- **三级滑动窗口分块 + Anthropic Contextual Retrieval**：上传 PDF / Word / Excel 后切分为 L1 / L2 / L3 三层分块；入库时通过 [contextual_enrichment.py](backend/rag/contextual_enrichment.py) 为每个 L3 叶子块注入文档/章节级定位上下文前缀（支持 `llm` / `heuristic` / `auto` 模式），再统一构建稠密向量与全文倒排索引，避免断章切片导致的召回丢失；L1 / L2 父块存入 PostgreSQL + Redis DocStore。
- **Milvus 2.5 原生中文 BM25 全文检索 + 混合检索**：升级为 Milvus 2.5 服务端原生 `FunctionType.BM25` + `chinese`（Jieba）分析器，服务端分布式维护中文分词、数字/型号精确匹配与 IDF 统计；配合本地懒加载 `BAAI/bge-m3` 稠密向量执行 `AnnSearchRequest` + `RRFRanker` 混合检索。
- **先合并、再精排的正确管道 + 多引擎 Rerank**：在全候选池上先执行 L3 → L2 → L1 Auto-merging 聚合兄弟片段，再通过 [reranker.py](backend/rag/reranker.py)（`auto` 自动调度 Jina Rerank API 或本地多语言 Cross-Encoder `mmarco-mMiniLMv2-L12-H384-v1`，失败自动降级）严格基于**用户原始问题**精排（修复 HyDE 拿假设文档精排和父块丢失精排分数的缺陷）。
- **异步文档入库流水线（`IngestionJob`）**：管理员上传文档即时落盘并入队后台线程池执行（SHA-256 校验、按文件名并发加锁、解析/增强/索引全阶段进度追踪），前端实时轮询进度条，零阻塞 FastAPI 事件循环。
- **相关性门控与自适应查询重写**：基于 LangGraph 状态图，初次召回后由 `grade_documents` 节点做结构化相关性评估，未通过时自动路由 `step_back` / `hyde` / `complex` 策略重写查询并二次召回。

### 2. 显式 LangGraph Multi-Agent + 并行 Deep Research (`Send` API) + MCP 2.4 + HITL
- **Supervisor 意图路由 + 专家节点编排**（[multi_agent.py](backend/agents/multi_agent.py) + [routing.py](backend/agents/routing.py)）：替代黑盒单 ReAct Agent，构建显式可观测有向图：
  - `intent_router`（启发式快速路由 + 结构化 LLM 路由）→ 按意图精准分发至 `knowledge_expert`（RAG 2.0 子图）、`deep_research`（跨源并行深度研究）、`web_research_expert`（MCP 联网/新闻/网页深研）、`weather_expert`、`attachment_analyst` 或 `direct_chat` → `synthesize`（流式合成并输出 `[1][2]` 内联引用）→ `citation_verifier`（Self-RAG 核验）。
- **LangGraph `Send` 并行多专家 Deep Research + 证据反思循环**：
  - 用户开启顶栏「深度研究」开关或提出跨源对比问题时，`deep_research_planner` 将复杂任务拆解为 2~3 条互补子任务（本地知识库 + MCP 公网），通过 **LangGraph `Send` API 并发扇出**至多个 `research_worker` 并行执行（兼容 HITL 人工审批门控）。
  - 所有并行分支经带每轮重置哨兵的 Fan-in Reducer 汇聚至 `deep_research_reflector` 评估覆盖度与信息缺口；若发现证据不足，自动触发 **Round 2 精准并行补检**，最终经 `deep_research_aggregator` 跨源去重重编号 `[1..N]` 并输出结构化对比表格与交叉引用。
- **Model Context Protocol（MCP 2.4+）工具服务化**：
  - 独立 [server.py](backend/mcp_integration/server.py) 基于官方 `mcp 2.4` `MCPServer` 暴露 `web_search`、`latest_news`、`read_webpage`、`get_weather`、`kb_search` 工具与 `aurora://kb/stats` 资源（支持被本系统及 Claude Desktop / Cursor 等任意 MCP Host 接入）。
  - [gateway.py](backend/mcp_integration/gateway.py) 读取 [mcp_servers.json](mcp_servers.json) 动态发现 MCP Server 能力并通过标准 `stdio` JSON-RPC 调用，前端管理面板与 `GET /mcp/servers` 支持实时探测与热插拔扩展。
- **PostgreSQL 持久化 Checkpoint + Human-in-the-Loop（HITL）**：
  - [checkpointer.py](backend/agents/checkpointer.py) 实现基于 SQLAlchemy/PostgreSQL 的 `BaseCheckpointSaver`（持久化 `langgraph_checkpoints` / `blobs` / `writes` 三表）。
  - 外部网页抓取或用户开启前端「人工审批门控」时自动通过 LangGraph `interrupt()` 暂停并落盘状态，用户点击批准/拒绝后经 `POST /chat/resume`（`Command(resume=...)`）断点续传，跨服务重启不丢上下文。
- **Self-RAG 引用核验 & 可点击 `[1][2]` 原文溯源高亮**：
  - 后端先执行忽略代码块的确定性引用边界审计，再由 Self-RAG 核验节点评估忠实度分数（`groundedness_score`）；前端经 DOMPurify 清洗后通过安全 DOM 遍历将 `[1][2]` 渲染为可点击角标，点击直接高亮滚动定位对应知识库页码原文或网页来源。

### 3. Multi-KB 多租户知识库隔离、Redis 语义缓存与全链路可观测性
- **多知识库租户隔离（Multi-KB + RBAC）**（[kb_service.py](backend/services/kb_service.py)）：支持按 `kb_id` 创建公开共享或私有隔离知识库；Milvus 检索/删除采用参数化 `kb_id` 租户过滤（兼容存量动态字段集合），PostgreSQL 父块与入库任务均携带 `kb_id` 命名空间与防冲突主键（`{kb_id}::...`），删除知识库时级联清理 Milvus 向量、PostgreSQL 父块及对应语义缓存。
- **两级 Redis 语义缓存（Semantic Cache）**（[semantic_cache.py](backend/services/semantic_cache.py)）：
  - **L1 精确归一化哈希**（亚毫秒/十毫秒级响应，零向量化开销）+ **L2 `BAAI/bge-m3` 余弦语义匹配**（阈值 `0.85` 经同论文对抗负样本标定）。
  - 内置高危防护：**按 `kb_id` 隔离命名空间**、拦截实时类问题（天气/新闻/股价/URL）与多轮指代歧义、**仅缓存通过 Self-RAG 核验的知识库回答**，并在文档上传/删除时通过非阻塞 `SCAN` 自动精准失效该知识库缓存。
- **全链路耗时瀑布与 Token/成本监控看板**（[telemetry.py](backend/services/telemetry.py)）：逐请求记录 `cache_lookup_ms` / `intent_router_ms` / `specialist_exec_ms` / `synthesize_ms` / `citation_verify_ms`、`TTFT`、真实 `usage_metadata` Token 统计、估算人民币成本与 Self-RAG 忠实度；前端内置独立「监控看板」展示 P50/P95 延迟、语义缓存命中率与每条回复的可视化耗时瀑布条。

### 4. 多轮附件动态上下文工程（Context Engineering）
- **聊天多附件与动态上下文裁剪**（[attachments.py](backend/agents/attachments.py)）：首轮完整提取多份文本、代码、PDF、Word、Excel 附件并纳入编号引用来源；后续多轮对话自动对历史大附件执行**基于当前提问的按需摘录与无关压缩**，在保留完整数据库历史的同时大幅降低多轮 Token 膨胀与推理延迟。

### 5. 现代化 Vue 3 + Vite + TypeScript 工作台前端
- **零公网 CDN 依赖与严格 CSP 安全防护**：完全摆脱外部 JS CDN 与运行时模板编译，后端 CSP 彻底移除 `'unsafe-eval'`（`script-src 'self'`），前端经 Vite 代码分割与按需树摇（`highlight.js` 核心语言按需注册、`mermaid` 动态懒加载）实现极速首屏加载。
- **学术与工程富文本渲染引擎**（[markdown.ts](frontend/src/utils/markdown.ts)）：支持 **KaTeX** 行内/块级 LaTeX 数学公式（严格 `trust: false` 防 XSS）、**Mermaid** 流程图/架构图纯 SVG 渲染（自适应明暗主题）、18 种编程语言高亮与一键复制代码，所有 LLM 输出均经 **DOMPurify** 严格清洗与 fail-closed 兜底。
- **Perplexity / NotebookLM 级交互体验**：全视口双主题工作台（Light / Dark Mode 自动记忆）、可搜索与自动命名的历史会话（支持内联重命名）、右侧滑出式**「原文溯源与证据抽屉」**（点击正文 `[1][2]` 高亮展示完整 Auto-merged 父块与页码）、智能吸底滚动 + 拖拽/粘贴多附件、消息级操作栏（复制 / 重新生成 / 编辑重发 / 👍👎 反馈）、基于 **Chart.js** 的监控看板可视化图表，以及面向全体用户的私有知识库文档上传（含 PDF / Word / Excel / Markdown / TXT）工作台。

### 6. 生产级运维、多 Worker 健壮性与容器化 CI
- **分布式限流与运维探针**：新增 [rate_limit.py](backend/core/rate_limit.py)（基于 Redis ZSET 滑动窗口 + 进程内线程安全降级），保护登录/注册（按 IP）与对话接口（按用户）防爆破防刷；提供无鉴权 `GET /healthz` 存活探针与实时探测 PostgreSQL / Redis / Milvus 延迟的 `GET /readyz` 就绪探针。
- **多 Worker 一致性与自愈**：语义缓存统计迁移至 Redis Hash 原子递增（多 Uvicorn Worker 共享全局计数不分裂）；服务启动 `lifespan` 自动回收异常重启遗留的僵尸 `IngestionJob`，防止前端进度条永久卡死。
- **全栈容器化与 CI 门禁**：提供多阶段 [Dockerfile](Dockerfile)（Node 22 构建前端 + Python 3.12 精简运行时 + 非 root 用户 + `HEALTHCHECK`）与 `docker compose --profile fullstack up -d --build` 全栈编排，以及 [.github/workflows/ci.yml](.github/workflows/ci.yml) 自动执行静态审计、75 项 `pytest`、TypeScript 检查与 Vite 构建。
- **JWT + RBAC 与存储加速**：PBKDF2-SHA256 密码哈希（兼容历史 bcrypt）、PostgreSQL 增量持久化 + Redis Cache-Aside + 超长会话无损滚动摘要。

---

## 项目结构

```text
AuroraAgent/
├── backend/                     # 分层模块化后端架构
│   ├── app.py                   # FastAPI 入口、lifespan 自愈、CORS 与安全响应头、静态资源挂载
│   ├── core/                    # 基础设施与安全内核
│   │   ├── config.py            # 统一路径常量（PROJECT_ROOT / DATA_DIR / UPLOAD_DIR / FRONTEND_DIST_DIR）
│   │   ├── auth.py              # JWT 鉴权、PBKDF2 密码哈希、RBAC 权限校验
│   │   ├── security.py          # 文件名清洗、路径边界、CORS 策略、SSRF 防护
│   │   ├── cache.py             # Redis JSON / Hash 缓存与非阻塞 SCAN 模式失效
│   │   └── rate_limit.py        # 分布式 Redis ZSET 滑动窗口限流器（带内存降级）
│   ├── db/                      # 数据持久化层
│   │   ├── database.py          # SQLAlchemy 引擎、幂等列迁移与默认知识库初始化
│   │   └── models.py            # ORM 模型（User / ChatSession / ChatMessage / ParentChunk / IngestionJob / KnowledgeBase / RequestTelemetry / LangGraph Checkpoints）
│   ├── schemas/                 # 按领域拆分的 Pydantic v2 请求与响应模型
│   │   ├── auth.py              # 登录 / 注册 / 当前用户模型
│   │   ├── chat.py              # 对话 / HITL 恢复 / 会话 / 反馈模型
│   │   ├── documents.py         # 文档上传 / 列表 / 异步入库任务模型
│   │   ├── kb.py                # Multi-KB / MCP Server 状态模型
│   │   └── telemetry.py         # 可观测指标汇总与语义缓存清理模型
│   ├── api/                     # 按业务领域拆分的 FastAPI APIRouter 路由层
│   │   ├── deps.py              # 共享服务单例、安全流式上传与统一依赖入口
│   │   ├── health.py            # /healthz 存活探针与 /readyz 依赖就绪探针
│   │   ├── auth.py              # /auth/* 认证与限流路由
│   │   ├── chat.py              # /chat、/chat/stream SSE 与 /chat/resume HITL 路由
│   │   ├── sessions.py          # /sessions/* 会话管理与 /feedback 满意度反馈路由
│   │   ├── knowledge_bases.py   # /kbs/* 多知识库租户管理与级联删除路由
│   │   ├── documents.py         # /documents/* 文档上传、异步入库轮询与删除路由
│   │   ├── metrics.py           # /metrics/summary 看板汇总与 /cache/semantic 管理路由
│   │   └── mcp.py               # /mcp/servers 动态能力探测路由
│   ├── agents/                  # Multi-Agent 编排、深度研究与会话运行时
│   │   ├── runtime.py           # 对话调度入口、ContextVar 隔离流式输出、HITL 恢复与滚窗摘要
│   │   ├── storage.py           # 增量消息存储、自动会话命名、Redis Cache-Aside 与单 SQL 列表聚合
│   │   ├── multi_agent.py       # 显式 LangGraph Multi-Agent、Send 并行 Deep Research + Reflection 与 Self-RAG
│   │   ├── routing.py           # 意图路由模型、确定性引用越界审计与 Deep Research 结构化 Schema
│   │   ├── checkpointer.py      # PostgreSQL / SQLAlchemy LangGraph 持久化 Checkpointer
│   │   ├── tools.py             # 请求级隔离 TurnExecutionContext 与兼容工具集
│   │   └── attachments.py       # 聊天多附件校验、解析与历史按需上下文裁剪
│   ├── rag/                     # Agentic RAG 2.0 检索与异步入库引擎
│   │   ├── pipeline.py          # LangGraph RAG 工作流（检索 -> 评分 -> 重写 -> 原问题精排二次召回）
│   │   ├── retriever.py         # Milvus 2.5 Hybrid/Dense/BM25 检索 -> Auto-merging -> Rerank 管道
│   │   ├── reranker.py          # 可插拔多引擎精排（Jina API / 本地多语言 Cross-Encoder 自动降级）
│   │   ├── contextual_enrichment.py # Anthropic Contextual Retrieval 上下文前缀增强（LLM / 启发式）
│   │   ├── ingestion.py         # 异步文档入库线程池、SHA-256 校验、进度追踪与僵尸任务恢复
│   │   ├── document_loader.py   # PDF / Word / Excel / Markdown / TXT 加载与三级滑动窗口分块
│   │   ├── embedding.py         # 线程安全懒加载 BGE-M3 稠密向量 + 兼容层分词
│   │   ├── milvus_client.py     # Milvus 2.5 原生中文 BM25 Function、混合检索、参数化过滤与断连重连
│   │   ├── milvus_writer.py     # Contextual 增强分块批量向量化入库
│   │   └── parent_chunk_store.py # L1/L2 父块存储（PostgreSQL + Redis）
│   ├── mcp_integration/         # MCP 2.4+ 工具服务化（规避与 PyPI mcp 包重名）
│   │   ├── server.py            # 独立 MCP 2.4+ 工具与资源服务端（stdio / streamable-http）
│   │   └── gateway.py           # 配置化 MCP 2.4+ Client 网关（动态发现与 JSON-RPC 调用）
│   └── services/                # 领域服务层
│       ├── kb_service.py        # Multi-KB 多租户知识库管理、RBAC 权限隔离与级联清理
│       ├── semantic_cache.py    # Redis 两级语义缓存（L1 哈希 + L2 BGE-M3 + 多 Worker Redis Hash 统计）
│       └── telemetry.py         # 全链路节点耗时瀑布、TTFT、Token/成本统计与满意度反馈聚合
├── frontend/                    # Vue 3 + Vite + TypeScript 模块化工作台
│   ├── package.json             # 前端依赖（Vue 3 / Lucide / KaTeX / Mermaid / Chart.js / DOMPurify）
│   ├── vite.config.ts           # Vite 构建分包与本地开发代理配置
│   ├── index.html               # 应用入口
│   └── src/
│       ├── main.ts              # 应用启动入口
│       ├── App.vue              # 极简根壳层（组合认证、工作台状态与页面视图）
│       ├── api/                 # 按域拆分的类型化 API 客户端（client / sse / auth / chat / kb / metrics / index）
│       ├── composables/         # 可复用响应式状态（useAuth / useChatWorkspace / useTheme / useToast / useConfirm）
│       ├── views/               # 页面级视图（AuthView / ChatView / KnowledgeBaseView / MetricsView）
│       ├── components/          # 按域分组的可复用组件
│       │   ├── common/          # 通用反馈组件（ConfirmModal / ToastContainer）
│       │   ├── layout/          # 布局导航组件（SidebarNav）
│       │   └── chat/            # 对话领域组件（ChatMessageItem / SourceDrawer）
│       ├── types/               # 全局 TypeScript 接口定义（api.ts）
│       ├── utils/               # 富文本与格式化工具（markdown.ts / format.ts）
│       └── styles/              # 模块化设计系统（tokens / base / layout / chat / markdown / pages / index）
├── docs/
│   └── FEATURE_GUIDE.md         # 完整功能清单与底层工程实现文档
├── eval/
│   ├── dataset.json             # 18 题多维度黄金评测集（数值超参、架构、消融、跨页可解释性）
│   ├── run_ablation.py          # 可复现 RAG 消融实验与 LLM-as-a-Judge 评测脚本
│   ├── benchmark_semantic_cache.py # 真实集群 Redis 语义缓存性能与对抗负样本 FPR 压测脚本
│   ├── langsmith_eval.py        # LangSmith 端到端评测脚本
│   └── reports/                 # 生成的量化评测与语义缓存压测报告（Markdown + JSON）
├── scripts/
│   └── rebuild_knowledge_base.py # 一键重建 Milvus 2.5 原生中文 BM25 集合并无损重灌文档
├── mcp_servers.json             # MCP 2.4+ 外部与内置工具服务注册表
├── tests/                       # P0–P4 并发、安全、RAG 2.0、MCP、HITL、Deep Research、限流与探针 75 项回归测试
├── Dockerfile                   # 多阶段全栈容器构建（Node 22 前端构建 + Python 3.12 精简运行）
├── docker-compose.yml           # PostgreSQL / Redis / Milvus / etcd / MinIO / Attu / 全栈 App 编排
├── .github/workflows/ci.yml     # GitHub Actions CI（Python 静态审计 + Pytest + Vue-TSC + Vite Build）
├── pyproject.toml               # Python 依赖配置
├── .env.example                 # 环境变量配置模板
└── PROJECT_OVERVIEW.md          # 系统功能与工具能力说明
```

---

## 快速开始

### 1. 环境准备
- Python `>= 3.12`
- Node.js `>= 20`（用于构建 Vue 3 + Vite 前端）
- 包管理工具：`uv`（推荐）或 `pip`
- Docker & Docker Compose（运行 PostgreSQL、Redis、Milvus 依赖）

### 2. 安装依赖

```bash
# 使用 uv（推荐）
uv sync
```

或使用 `pip`：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -U pip
pip install -e .
```

### 3. 配置环境变量

复制模板并填入你的模型与工具密钥：

```bash
cp .env.example .env
```

关键配置项见 `.env.example`，主要包括：
- LLM 配置：`ARK_API_KEY`、`MODEL`、`GRADE_MODEL`、`BASE_URL`
- 向量模型：`EMBEDDING_MODEL`（默认 `BAAI/bge-m3`）、`EMBEDDING_DEVICE`、`DENSE_EMBEDDING_DIM`
- 数据库与向量库：`DATABASE_URL`、`REDIS_URL`、`MILVUS_HOST`、`MILVUS_PORT`
- 鉴权配置：`JWT_SECRET_KEY`、`ADMIN_INVITE_CODE`
- 可选增强：`RERANK_*`、`TAVILY_API_KEY`、`FIRECRAWL_API_KEY`、`NEWSAPI_KEY`、`AMAP_*`

### 4. 启动基础设施或全栈容器

```bash
# 方式 A：本地开发模式（仅启动基础中间件，应用在宿主机运行便于调试）
docker compose up -d
docker compose ps

# 方式 B：全栈容器化一键启动（自动多阶段构建前端 + 后端并挂载健康检查）
docker compose --profile fullstack up -d --build
```

默认端口：
- PostgreSQL：`5432`
- Redis：`6379`
- Milvus：`19530`（健康检查 `9091`）
- MinIO：`9000`（Console `9001`）
- Attu（Milvus 管理界面）：`8080`

### 5. 构建前端并启动应用

```bash
# 首次运行或修改前端后，安装并构建 Vue 3 + Vite 生产静态资源至 frontend/dist
cd frontend && npm install && npm run build && cd ..

# 启动后端（自动挂载 frontend/dist 并启用严格 CSP）
uv run python backend/app.py
```

如需前端热重载开发模式，可另开终端运行 `cd frontend && npm run dev`（访问 `http://localhost:5173`，自动代理后端接口至 `8000`）。

访问地址：
- Web 工作台：`http://127.0.0.1:8000/`
- Swagger API 文档：`http://127.0.0.1:8000/docs`

### 6. 运行自动化测试与 RAG 消融评测

```bash
# 运行全部 75 项并发、安全、存储、RAG 2.0、MCP/HITL、Deep Research、限流与探针回归测试
uv run pytest -v

# 重建 Milvus 2.5 原生中文 BM25 + Contextual Retrieval 集合并重灌本地文档
uv run python scripts/rebuild_knowledge_base.py

# 运行可复现 RAG 消融实验并输出 eval/reports/ablation_report.md
uv run python eval/run_ablation.py --compare-contextual --with-llm-judge

# 运行真实集群 Redis 语义缓存与对抗负样本压测并输出 eval/reports/semantic_cache_benchmark.md
uv run python eval/benchmark_semantic_cache.py
```

---

## RAG 2.0 真实消融评测结果（18 题黄金测试集）

在本地 `Milvus 2.5.14` + `BAAI/bge-m3` + `mmarco-mMiniLMv2-L12-H384-v1`（CPU）实测结果（完整报告见 [eval/reports/ablation_report.md](eval/reports/ablation_report.md)）：

| 检索与精排配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | 关键证据 Recall@5 | P50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_dense_only`（纯 BGE-M3） | 66.7% | 88.9% | 94.4% | 0.7917 | 91.2% | 166.3 |
| `2_bm25_native_only`（Milvus 2.5 原生中文 BM25） | 66.7% | 94.4% | 94.4% | 0.7963 | 91.2% | **3.0** |
| `4_hybrid_automerge`（混合检索 + 三级 Auto-merging） | 83.3% | 94.4% | 94.4% | 0.8889 | 89.8% | 171.0 |
| `5_hybrid_automerge_rerank`（混合 + Auto-merging + Cross-Encoder 精排） | **88.9%** | **94.4%** | **94.4%** | **0.9167** | **93.1%** | 1935.3 |

- **核心收益**：相比纯稠密检索，完整 P1 管线将 **Hit@1 提升 +22.2%（66.7% → 88.9%）**、**MRR@5 提升 +0.1250（0.7917 → 0.9167）**；仅启用 `Hybrid + Auto-merging` 即可在 `171ms` P50 延迟下取得 **+16.6% Hit@1 增益**；端到端 LLM-as-a-Judge 评测平均 **Faithfulness 100.0%、Answer Relevancy 100.0%**。

## Redis 语义缓存与对抗负样本实测压测结果

在真实 Docker 栈（PostgreSQL + Redis + Milvus 2.5.14 + `BAAI/bge-m3` + Ark LLM）稳态实测（完整报告见 [eval/reports/semantic_cache_benchmark.md](eval/reports/semantic_cache_benchmark.md)）：

| 路径 | 命中率 | 平均端到端延迟 (ms) | 相对冷路径加速比 | 消耗 Token |
| :--- | :---: | :---: | :---: | :---: |
| 冷路径（完整 RAG 2.0 + Multi-Agent + Self-RAG） | 0% (Miss) | **4096.6** | 1.0× | 10167 |
| L2 语义缓存命中（同义改写提问，阈值 `0.85`） | **100.0%** | **98.2** | **41.7×** | **0**（降幅 **100.0%**） |
| L1 精确哈希命中（重复提问，零向量化开销） | **100.0%** | **13.3** | **308.8×** | **0**（降幅 **100.0%**） |

- **误命中防线校验（False Positive Audit）**：对 4 组同论文、同模型名但提问维度不同的对抗负样本实测，**误命中率 FPR = 0.0%**（最高负样本余弦相似度 `0.7498` < 阈值 `0.85`，保持 `> 0.10` 安全间隔）。

---

## API 概览

| 模块 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| 运维探针 | `GET /healthz`、`GET /readyz` | 轻量存活探针与 PostgreSQL / Redis / Milvus 真实连通性及延迟就绪探针 |
| 认证 | `POST /auth/register`、`POST /auth/login`、`GET /auth/me` | 注册、登录（JWT + IP 滑窗限流）、当前用户信息 |
| 对话 | `POST /chat`、`POST /chat/stream`、`POST /chat/resume` | 普通/流式对话（支持 `kb_id`、`deep_research` 并行深度研究、多附件、审批开关与语义缓存）、HITL 恢复 |
| 多知识库 | `GET /kbs`、`POST /kbs`、`DELETE /kbs/{kb_id}` | Multi-KB 列表（按 RBAC 过滤）、创建公开/私有库、级联删除向量/父块/缓存 |
| 可观测与缓存 | `GET /metrics/summary`、`DELETE /cache/semantic` | 全链路 P50/P95、TTFT、缓存命中率、Token/成本与耗时瀑布聚合；手动清理缓存 |
| MCP 生态 | `GET /mcp/servers` | 动态发现并探测 MCP 2.4+ 服务端工具与资源 Schema |
| 会话与反馈 | `GET /sessions`、`GET /sessions/{session_id}`、`PATCH /sessions/{session_id}`、`DELETE /sessions/{session_id}`、`POST /feedback` | 自动命名会话列表、重命名、删除与 👍/👎 满意度反馈记录 |
| 文档管理 | `GET /documents`、`POST /documents/upload`、`GET /documents/jobs`、`GET /documents/jobs/{job_id}`、`DELETE /documents/{filename}` | 按 `kb_id` 租户权限管理（支持 PDF/Word/Excel/MD/TXT，普通用户可管理私有库） |

---

## 升级路线图

- [x] **P0 并发、数据一致性与安全治理**：完成 `ContextVar` 请求级隔离消除多用户串流、增量消息持久化与无损滚动摘要、单条聚合 SQL 消除 N+1、Milvus 参数化过滤防注入、上传路径边界校验与限流、SSRF/CORS/CSP 加固、前端 DOMPurify 防 XSS 及 53 项回归测试。
- [x] **P1 RAG 2.0 深度架构 + 上下文工程 + 量化消融评测**：完成 Milvus 2.5 原生中文 BM25 全文检索、Anthropic Contextual Retrieval、Auto-merging → Rerank 管道修复与多引擎精排（Jina / 本地 Cross-Encoder）、异步文档入库队列与进度条、多轮附件动态上下文裁剪及 18 题真实消融评测闭环（Hit@1 66.7% → 88.9%，MRR@5 0.7917 → 0.9167）。
- [x] **P2 前沿 Agent 架构演进**：接入官方 Model Context Protocol（MCP 2.4+）工具服务化与动态网关、升级为显式 LangGraph Multi-Agent 状态机（意图路由 + 专业节点 + Self-RAG 引用核验）、PostgreSQL 持久化 Checkpoint 断点续传与 HITL 人工审批恢复、前端可点击 `[1][2]` 原文溯源高亮及 66 项全链路测试。
- [x] **P3 生产级性能优化与企业特性**：完成 Multi-KB 多租户知识库隔离与 RBAC 级联清理、Redis L1+L2 语义缓存（含自动失效与对抗负样本 0% FPR 标定，L2 41.7× / L1 308.8× 加速）、全链路耗时瀑布与 Token/成本可观测性看板及 69 项全量回归测试。
- [x] **P3.5 前端工程化与产品级工作台升级**：完成 Vue 3 + Vite + TypeScript 模块化重构（彻底移除 CDN 与 CSP `'unsafe-eval'`）、明暗双主题、KaTeX 公式与 Mermaid 纯 SVG 渲染、右侧原文溯源抽屉、Chart.js 可视化看板、会话自动命名/搜索/重命名、👍/👎 反馈闭环及普通用户私有知识库文档管理。
- [x] **P4 并行 Deep Research 与生产级工程封口**：完成 LangGraph `Send` 并行多专家深度研究（Planner 拆解 + 跨源并发扇出 + Evidence Reflection 二轮补检 + 跨源交叉引用与 HITL 协同）、`/healthz` & `/readyz` 探针、Redis ZSET 滑动窗口限流、多 Worker 共享 Redis Hash 统计、启动僵尸任务自愈、多阶段 `Dockerfile` 全栈编排与 GitHub Actions CI（75 项全量回归测试通过）。

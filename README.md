# AuroraAgent

AuroraAgent 是一个基于 **FastAPI + Vue 3 (Vite + TypeScript) + LangChain / LangGraph + MCP 2.4 + Milvus 2.5 + PostgreSQL + Redis** 构建的全栈 **Agentic RAG 与多智能体智能工作台**。

系统支持用户认证与 RBAC 权限隔离、多轮流式对话、聊天附件理解、本地知识库混合检索（稠密向量 + BM25 稀疏向量 + RRF + Rerank + 三级分块 Auto-merging + 查询重写）、联网搜索/新闻检索/网页阅读等外部工具调用，以及全链路检索与思考步骤的实时可视化。

---

## 核心特性

### 1. Agentic RAG 2.0 知识库检索工作流（LangGraph + Milvus 2.5）
- **三级滑动窗口分块 + Anthropic Contextual Retrieval**：上传 PDF / Word / Excel 后切分为 L1 / L2 / L3 三层分块；入库时通过 [contextual_enrichment.py](backend/contextual_enrichment.py) 为每个 L3 叶子块注入文档/章节级定位上下文前缀（支持 `llm` / `heuristic` / `auto` 模式），再统一构建稠密向量与全文倒排索引，避免断章切片导致的召回丢失；L1 / L2 父块存入 PostgreSQL + Redis DocStore。
- **Milvus 2.5 原生中文 BM25 全文检索 + 混合检索**：升级为 Milvus 2.5 服务端原生 `FunctionType.BM25` + `chinese`（Jieba）分析器，服务端分布式维护中文分词、数字/型号精确匹配与 IDF 统计；配合本地懒加载 `BAAI/bge-m3` 稠密向量执行 `AnnSearchRequest` + `RRFRanker` 混合检索。
- **先合并、再精排的正确管道 + 多引擎 Rerank**：在全候选池上先执行 L3 → L2 → L1 Auto-merging 聚合兄弟片段，再通过 [reranker.py](backend/reranker.py)（`auto` 自动调度 Jina Rerank API 或本地多语言 Cross-Encoder `mmarco-mMiniLMv2-L12-H384-v1`，失败自动降级）严格基于**用户原始问题**精排（修复 HyDE 拿假设文档精排和父块丢失精排分数的缺陷）。
- **异步文档入库流水线（`IngestionJob`）**：管理员上传文档即时落盘并入队后台线程池执行（SHA-256 校验、按文件名并发加锁、解析/增强/索引全阶段进度追踪），前端实时轮询进度条，零阻塞 FastAPI 事件循环。
- **相关性门控与自适应查询重写**：基于 LangGraph 状态图，初次召回后由 `grade_documents` 节点做结构化相关性评估，未通过时自动路由 `step_back` / `hyde` / `complex` 策略重写查询并二次召回。

### 2. 显式 LangGraph Multi-Agent 状态机 + Model Context Protocol（MCP 2.4）+ HITL
- **Supervisor 意图路由 + 专家节点编排**（`backend/multi_agent.py`）：替代黑盒单 ReAct Agent，构建显式可观测有向图：
  - `intent_router`（启发式快速路由 + 结构化 LLM 路由）→ 按意图精准分发至 `knowledge_expert`（RAG 2.0 子图）、`web_research_expert`（MCP 联网/新闻/网页深研）、`weather_expert`、`attachment_analyst` 或 `direct_chat` → `synthesize`（流式合成并输出 `[1][2]` 内联引用）→ `citation_verifier`（Self-RAG 核验）。
- **Model Context Protocol（MCP 2.4+）工具服务化**：
  - 独立 [mcp_tools_server.py](backend/mcp_tools_server.py) 基于官方 `mcp 2.4` `MCPServer` 暴露 `web_search`、`latest_news`、`read_webpage`、`get_weather`、`kb_search` 工具与 `aurora://kb/stats` 资源（支持被本系统及 Claude Desktop / Cursor 等任意 MCP Host 接入）。
  - [mcp_gateway.py](backend/mcp_gateway.py) 读取 [mcp_servers.json](mcp_servers.json) 动态发现 MCP Server 能力并通过标准 `stdio` JSON-RPC 调用，前端管理面板与 `GET /mcp/servers` 支持实时探测与热插拔扩展。
- **PostgreSQL 持久化 Checkpoint + Human-in-the-Loop（HITL）**：
  - [checkpointer.py](backend/checkpointer.py) 实现基于 SQLAlchemy/PostgreSQL 的 `BaseCheckpointSaver`（持久化 `langgraph_checkpoints` / `blobs` / `writes` 三表）。
  - 外部网页抓取或用户开启前端「人工审批门控」时自动通过 LangGraph `interrupt()` 暂停并落盘状态，用户点击批准/拒绝后经 `POST /chat/resume`（`Command(resume=...)`）断点续传，跨服务重启不丢上下文。
- **Self-RAG 引用核验 & 可点击 `[1][2]` 原文溯源高亮**：
  - 后端先执行忽略代码块的确定性引用边界审计，再由 Self-RAG 核验节点评估忠实度分数（`groundedness_score`）；前端经 DOMPurify 清洗后通过安全 DOM 遍历将 `[1][2]` 渲染为可点击角标，点击直接高亮滚动定位对应知识库页码原文或网页来源。

### 3. Multi-KB 多租户知识库隔离、Redis 语义缓存与全链路可观测性
- **多知识库租户隔离（Multi-KB + RBAC）**（[kb_service.py](backend/kb_service.py)）：支持按 `kb_id` 创建公开共享或私有隔离知识库；Milvus 检索/删除采用参数化 `kb_id` 租户过滤（兼容存量动态字段集合），PostgreSQL 父块与入库任务均携带 `kb_id` 命名空间与防冲突主键（`{kb_id}::...`），删除知识库时级联清理 Milvus 向量、PostgreSQL 父块及对应语义缓存。
- **两级 Redis 语义缓存（Semantic Cache）**（[semantic_cache.py](backend/semantic_cache.py)）：
  - **L1 精确归一化哈希**（亚毫秒/十毫秒级响应，零向量化开销）+ **L2 `BAAI/bge-m3` 余弦语义匹配**（阈值 `0.85` 经同论文对抗负样本标定）。
  - 内置高危防护：**按 `kb_id` 隔离命名空间**、拦截实时类问题（天气/新闻/股价/URL）与多轮指代歧义、**仅缓存通过 Self-RAG 核验的知识库回答**，并在文档上传/删除时通过非阻塞 `SCAN` 自动精准失效该知识库缓存。
- **全链路耗时瀑布与 Token/成本监控看板**（[telemetry.py](backend/telemetry.py)）：逐请求记录 `cache_lookup_ms` / `intent_router_ms` / `specialist_exec_ms` / `synthesize_ms` / `citation_verify_ms`、`TTFT`、真实 `usage_metadata` Token 统计、估算人民币成本与 Self-RAG 忠实度；前端内置独立「监控看板」展示 P50/P95 延迟、语义缓存命中率与每条回复的可视化耗时瀑布条。

### 4. 多轮附件动态上下文工程（Context Engineering）
- **聊天多附件与动态上下文裁剪**（`backend/chat_attachments.py`）：首轮完整提取多份文本、代码、PDF、Word、Excel 附件并纳入编号引用来源；后续多轮对话自动对历史大附件执行**基于当前提问的按需摘录与无关压缩**，在保留完整数据库历史的同时大幅降低多轮 Token 膨胀与推理延迟。

### 5. 现代化 Vue 3 + Vite + TypeScript 工作台前端
- **零公网 CDN 依赖与严格 CSP 安全防护**：完全摆脱外部 JS CDN 与运行时模板编译，后端 CSP 彻底移除 `'unsafe-eval'`（`script-src 'self'`），前端经 Vite 代码分割与按需树摇（`highlight.js` 核心语言按需注册、`mermaid` 动态懒加载）实现极速首屏加载。
- **学术与工程富文本渲染引擎**（[markdown.ts](frontend/src/utils/markdown.ts)）：支持 **KaTeX** 行内/块级 LaTeX 数学公式（严格 `trust: false` 防 XSS）、**Mermaid** 流程图/架构图纯 SVG 渲染（自适应明暗主题）、18 种编程语言高亮与一键复制代码，所有 LLM 输出均经 **DOMPurify** 严格清洗与 fail-closed 兜底。
- **Perplexity / NotebookLM 级交互体验**：全视口双主题工作台（Light / Dark Mode 自动记忆）、可搜索与自动命名的历史会话（支持内联重命名）、右侧滑出式**「原文溯源与证据抽屉」**（点击正文 `[1][2]` 高亮展示完整 Auto-merged 父块与页码）、智能吸底滚动 + 拖拽/粘贴多附件、消息级操作栏（复制 / 重新生成 / 编辑重发 / 👍👎 反馈）、基于 **Chart.js** 的监控看板可视化图表，以及面向全体用户的私有知识库文档上传（含 PDF / Word / Excel / Markdown / TXT）工作台。

### 6. 用户认证、权限与存储缓存
- **JWT + RBAC 权限控制**：区分普通用户（`user`）与管理员（`admin`，支持邀请码注册）；普通用户按账号隔离会话历史，管理员负责知识库文档的上传与删除。
- **密码安全**：默认采用 PBKDF2-SHA256 哈希存储，同时兼容历史 bcrypt 校验。
- **PostgreSQL + Redis 读写加速**：用户、会话、消息及父级分块持久化至 PostgreSQL，热点会话与父块由 Redis 缓存并在变更时自动失效；超长会话支持自动摘要压缩。

---

## 项目结构

```text
AuroraAgent/
├── backend/
│   ├── app.py                 # FastAPI 入口、lifespan、CORS 与安全响应头、静态资源挂载
│   ├── api.py                 # 认证、聊天/流式聊天、会话管理、文档安全上传与管理接口
│   ├── agent.py               # Multi-Agent 调度入口、ContextVar 流式隔离、HITL 恢复与增量存储
│   ├── multi_agent.py         # 显式 LangGraph Multi-Agent 状态机、HITL 门控与 Self-RAG 引用核验
│   ├── checkpointer.py        # PostgreSQL / SQLAlchemy LangGraph 持久化 Checkpointer
│   ├── kb_service.py          # Multi-KB 多租户知识库管理、RBAC 权限隔离与级联清理
│   ├── semantic_cache.py      # Redis 两级语义缓存（L1 精确哈希 + L2 BGE-M3 语义匹配 + 自动失效）
│   ├── telemetry.py           # 全链路节点耗时瀑布、TTFT、Token/成本统计与指标聚合
│   ├── mcp_tools_server.py    # 独立 MCP 2.4+ 工具与资源服务端（stdio / streamable-http）
│   ├── mcp_gateway.py         # 配置化 MCP 2.4+ Client 网关（动态发现与 JSON-RPC 调用）
│   ├── tools.py               # 请求级隔离 TurnExecutionContext 与兼容工具集
│   ├── security.py            # 文件名清洗、路径边界、CORS 策略、SSRF 与安全过滤工具
│   ├── chat_attachments.py    # 聊天附件校验、文本抽取与上下文拼装
│   ├── contextual_enrichment.py # Anthropic Contextual Retrieval 上下文前缀增强（LLM / 启发式）
│   ├── reranker.py            # 可插拔多引擎精排（Jina API / 本地多语言 Cross-Encoder 自动降级）
│   ├── ingestion.py           # 异步文档入库线程池、SHA-256 校验与 IngestionJob 进度追踪
│   ├── rag_pipeline.py        # LangGraph RAG 工作流（检索 -> 评分 -> 重写 -> 原问题精排二次召回）
│   ├── rag_utils.py           # Milvus 2.5 Hybrid/Dense/BM25 检索 -> Auto-merging -> Rerank 管道
│   ├── document_loader.py     # PDF / Word / Excel 加载与三级分块
│   ├── embedding.py           # 线程安全懒加载 BGE-M3 稠密向量 + 兼容层分词
│   ├── milvus_client.py       # Milvus 2.5 原生中文 BM25 Function、混合检索、参数化过滤与断连重连
│   ├── milvus_writer.py       # Contextual 增强分块批量向量化入库
│   ├── parent_chunk_store.py  # L1/L2 父块存储（PostgreSQL + Redis）
│   ├── auth.py                # JWT 鉴权、PBKDF2 密码哈希、RBAC 权限校验
│   ├── database.py            # SQLAlchemy 引擎、幂等列迁移与默认知识库初始化
│   ├── models.py              # User / ChatSession / ChatMessage / ParentChunk / IngestionJob / KnowledgeBase / RequestTelemetry
│   ├── cache.py               # Redis JSON 缓存与非阻塞 SCAN 模式失效封装
│   └── schemas.py             # Pydantic 请求与响应模型
├── frontend/                  # Vue 3 + Vite + TypeScript 现代化多智能体工作台
│   ├── package.json           # 前端依赖（Vue 3 / Lucide / KaTeX / Mermaid / Chart.js / DOMPurify）
│   ├── vite.config.ts         # Vite 构建分包与本地 /api 开发代理配置
│   ├── index.html             # 应用入口
│   └── src/
│       ├── App.vue            # 应用总控（认证态、SSE 流式消费、会话与反馈联动）
│       ├── components/        # 模块化组件（ChatWorkspace / ChatMessageItem / SourceDrawer / KnowledgeBaseView / MetricsDashboard / SidebarNav / AuthView / Toast & ConfirmModal）
│       ├── composables/       # 主题切换（Dark/Light）、Toast 通知、Confirm 弹窗状态
│       ├── services/api.ts    # 类型化 API 客户端与 SSE 解析器
│       ├── utils/markdown.ts  # KaTeX + Marked + Highlight.js + DOMPurify + Mermaid 纯 SVG + [1][2] 引用引擎
│       └── styles/main.css    # 明暗双主题设计系统与响应式样式
├── eval/
│   ├── dataset.json           # 18 题多维度黄金评测集（数值超参、架构、消融、跨页可解释性）
│   ├── run_ablation.py        # 可复现 RAG 消融实验与 LLM-as-a-Judge 评测脚本
│   ├── benchmark_semantic_cache.py # 真实集群 Redis 语义缓存性能与对抗负样本 FPR 压测脚本
│   └── reports/               # 生成的量化评测与语义缓存压测报告（Markdown + JSON）
├── scripts/
│   └── rebuild_knowledge_base.py # 一键重建 Milvus 2.5 原生中文 BM25 集合并无损重灌文档
├── mcp_servers.json           # MCP 2.4+ 外部与内置工具服务注册表
├── tests/                     # P0–P3 并发、安全、RAG 2.0、MCP、HITL、语义缓存、多 KB 与 UX 70 项回归测试
├── docker-compose.yml         # PostgreSQL / Redis / Milvus / etcd / MinIO / Attu 编排
├── test_langsmith_eval.py     # LangSmith 评测脚本
├── pyproject.toml             # Python 依赖配置
├── .env.example               # 环境变量配置模板
└── PROJECT_OVERVIEW.md        # 系统功能与工具能力说明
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

### 4. 启动基础设施服务

```bash
docker compose up -d
docker compose ps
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
# 运行全部 70 项并发、安全、存储、RAG 2.0、MCP/HITL、语义缓存与多 KB 回归测试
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
| 认证 | `POST /auth/register`、`POST /auth/login`、`GET /auth/me` | 注册、登录（JWT）、当前用户信息 |
| 对话 | `POST /chat`、`POST /chat/stream`、`POST /chat/resume` | 普通/流式对话（支持 `kb_id`、多附件、审批开关与语义缓存）、HITL 断点续传恢复 |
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
- [x] **P3.5 前端工程化与产品级工作台升级**：完成 Vue 3 + Vite + TypeScript 模块化重构（彻底移除 CDN 与 CSP `'unsafe-eval'`）、明暗双主题、KaTeX 公式与 Mermaid 纯 SVG 渲染、右侧原文溯源抽屉、Chart.js 可视化看板、会话自动命名/搜索/重命名、👍/👎 反馈闭环及普通用户私有知识库文档管理（70 项全量测试通过）。

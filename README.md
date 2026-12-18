# AuroraAgent

AuroraAgent 是一个基于 **FastAPI + Vue 3 + LangChain / LangGraph + Milvus + PostgreSQL + Redis** 构建的全栈 **Agentic RAG 与多工具智能问答助手**。

系统支持用户认证与 RBAC 权限隔离、多轮流式对话、聊天附件理解、本地知识库混合检索（稠密向量 + BM25 稀疏向量 + RRF + Rerank + 三级分块 Auto-merging + 查询重写）、联网搜索/新闻检索/网页阅读等外部工具调用，以及全链路检索与思考步骤的实时可视化。

---

## 核心特性

### 1. Agentic RAG 知识库检索工作流（LangGraph）
- **三级滑动窗口分块 + Leaf-only 向量存储**：上传 PDF / Word / Excel 后切分为 L1 / L2 / L3 三层分块；仅 L3 叶子块向量化写入 Milvus，L1 / L2 父块存入 PostgreSQL + Redis DocStore。
- **混合检索（Hybrid Search）**：本地 `BAAI/bge-m3` 稠密向量 + 持久化 BM25 稀疏向量（`data/bm25_state.json`，支持增删增量同步），通过 Milvus `AnnSearchRequest` + `RRFRanker` 融合，并在稀疏检索失败时自动降级为纯稠密检索。
- **精排与自动合并**：支持接入 Jina Rerank（可选，未配置自动降级）及 L3 → L2 → L1 Auto-merging 上下文聚合。
- **相关性门控与自适应查询重写**：基于 LangGraph 状态图，初次召回后由 `grade_documents` 节点做结构化相关性评估，未通过时自动路由 `step_back` / `hyde` / `complex` 策略重写查询并二次召回。

### 2. 多工具调用与聊天附件
- **内置 5 个 Agent Tools**（`backend/tools.py`）：
  - `search_knowledge_base`：本地知识库混合检索与重排
  - `search_web`：基于 Tavily 的联网搜索
  - `get_latest_news`：基于 NewsAPI 的最新新闻头条检索
  - `read_webpage`：基于 Firecrawl 的网页正文清洗与阅读
  - `get_current_weather`：基于高德天气 API 的实时天气与预报查询
- **聊天多附件理解**（`backend/chat_attachments.py`）：支持在对话中直接上传多份文本、代码、PDF、Word、Excel 附件，自动抽取文本并组装为受控上下文（支持数量、单文件大小与总字数限制）。

### 3. 流式交互与全链路可观测性
- **SSE 流式输出与即时中断**：基于 `agent.astream(stream_mode="messages")` + `StreamingResponse` 逐 token 推送，配合前端 `AbortController` 与后端 `agent_task.cancel()` 随时终止生成。
- **实时工具/检索步骤推送**：通过 `asyncio.Queue` + `call_soon_threadsafe` 将同步工具执行进度实时推送至前端思考气泡，并在回复完成后持久化完整 `rag_trace`（召回片段、RRF 名次、Rerank 分数、重写策略、网页/新闻来源）。

### 4. 用户认证、权限与存储缓存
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
│   ├── agent.py               # Agent 初始化、ContextVar 流式调度、增量会话存储与无损滚动摘要
│   ├── tools.py               # 5 个 Agent Tools 与请求级隔离 TurnExecutionContext
│   ├── security.py            # 文件名清洗、路径边界、CORS 策略、SSRF 与安全过滤工具
│   ├── chat_attachments.py    # 聊天附件校验、文本抽取与上下文拼装
│   ├── rag_pipeline.py        # LangGraph RAG 工作流（检索 -> 评分 -> 重写 -> 二次召回）
│   ├── rag_utils.py           # Hybrid/Dense 检索、Jina Rerank、Auto-merging、Step-back/HyDE
│   ├── document_loader.py     # PDF / Word / Excel 加载与三级分块
│   ├── embedding.py           # 本地 BGE-M3 稠密向量 + BM25 稀疏向量（增量持久化）
│   ├── milvus_client.py       # Milvus 集合管理、混合检索、参数化过滤与断连重连
│   ├── milvus_writer.py       # 文档批量向量化入库
│   ├── parent_chunk_store.py  # L1/L2 父块存储（PostgreSQL + Redis）
│   ├── auth.py                # JWT 鉴权、PBKDF2 密码哈希、RBAC 权限校验
│   ├── database.py            # SQLAlchemy 引擎与建表初始化
│   ├── models.py              # User / ChatSession / ChatMessage / ParentChunk ORM 模型
│   ├── cache.py               # Redis JSON 缓存封装
│   └── schemas.py             # Pydantic 请求与响应模型
├── frontend/
│   ├── index.html             # 极光助手 Vue 3 单页结构（集成 DOMPurify XSS 防护）
│   ├── script.js              # SSE 流解析、思考状态机、安全 Markdown 渲染、附件与文档管理
│   └── style.css              # 页面样式
├── tests/                     # 并发隔离、增量持久化、安全加固自动化回归测试套件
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

### 5. 启动应用

```bash
uv run python backend/app.py
```

访问地址：
- Web 界面：`http://127.0.0.1:8000/`
- Swagger API 文档：`http://127.0.0.1:8000/docs`

### 6. 运行自动化测试

```bash
uv run pytest -v
```

---

## API 概览

| 模块 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| 认证 | `POST /auth/register`、`POST /auth/login`、`GET /auth/me` | 注册、登录（JWT）、当前用户信息 |
| 对话 | `POST /chat`、`POST /chat/stream` | 普通对话 / 流式 SSE 对话（支持 JSON 与多附件表单） |
| 会话 | `GET /sessions`、`GET /sessions/{session_id}`、`DELETE /sessions/{session_id}` | 用户隔离的历史会话管理 |
| 知识库（管理员） | `GET /documents`、`POST /documents/upload`、`DELETE /documents/{filename}` | 文档列表、上传分块入库、删除向量与统计同步 |

---

## 后续升级规划

- [x] **P0 并发、数据一致性与安全治理**：完成 `ContextVar` 请求级隔离消除多用户串流、增量消息持久化与无损滚动摘要、单条聚合 SQL 消除 N+1、Milvus 参数化过滤防注入、上传路径边界校验与限流、SSRF/CORS/CSP 加固、前端 DOMPurify 防 XSS 及 53 项回归测试。
- [ ] **P1 RAG 检索与评测闭环**：优化 Rerank 与 Auto-merging 顺序及中文/数字分词，异步化文档入库任务队列，搭建 RAGAS / LLM-as-a-Judge 自动化消融评测体系。
- [ ] **P2 Agent 架构演进**：升级为多子图可控工作流（意图路由、引用溯源核验、附件临时检索索引及人工介入 Checkpoint）。

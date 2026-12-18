# AuroraAgent 项目说明

## 1. 项目简介

AuroraAgent 是一个基于 `FastAPI + 静态 Vue3 前端 + PostgreSQL + Redis + Milvus` 的 RAG 与多工具 AI 聊天应用。

它当前已经具备这几类核心能力：

- AI 聊天与流式回复
- 本地知识库问答
- 大模型 Tool Calling
- 聊天附件理解
- 会话持久化与历史管理
- 管理员文档上传与知识库维护

当前 WebUI 的视觉品牌为“极光助手 / Aurora Assistant”科技风界面。

---

## 2. 已实现的主要功能

### 2.1 用户与权限

- 用户注册、登录
- JWT 鉴权
- 普通用户 / 管理员角色区分
- 管理员可进入文档管理页面

### 2.2 聊天能力

- 普通多轮聊天
- SSE 流式输出
- 停止生成
- 会话历史查看、切换、删除
- 回复中展示工具步骤
- 回复后展示检索过程、工具调用、网页结果、新闻结果

### 2.3 聊天附件

- 支持在输入框左侧上传多个附件
- 附件内容会先被后端提取文本，再与用户问题一起交给模型
- 当前支持的附件类型包括：
  - 文本类：`txt` `md` `markdown` `json` `csv` `log` `html` `xml` `yaml` `yml` `toml`
  - 代码类：`py` `js` `ts` `tsx` `sql` `java` `c` `cpp` `go` `sh` `ps1` 等
  - 文档类：`pdf` `doc` `docx` `xls` `xlsx`
- 默认限制：
  - 单次最多 `6` 个附件
  - 单个附件默认最大 `10 MB`

### 2.4 本地知识库 / RAG

- 管理员可上传文档进入知识库
- 文档会被切分、向量化并写入 Milvus
- 聊天时支持本地知识库检索问答
- 当前 RAG 相关链路已包含：
  - 向量检索
  - 稀疏检索 / BM25
  - Rerank
  - 查询改写 / 扩展
  - 检索 trace 展示

### 2.5 当前 WebUI 形态

当前前端已经从早期的可爱风，调整为更偏“极光 / 科技感”的界面：

- 主色调改成蓝色、青色系，整体是明亮科技风
- 字体改为 `Inter + Noto Sans SC`
- 左侧是固定导航栏，包含：
  - 新建会话
  - 历史记录
  - 管理员设置
- 中间主体是聊天区域，顶部有在线状态栏
- 空白态欢迎页会直接展示系统能力概览
- 消息区域已经做了结构化整理：
  - 用户消息与 AI 消息分开显示
  - 附件会以 chip 形式显示
  - AI 回复下方可展开“工具步骤”和“检索过程”
- 设置页已经是更清晰的双区块布局：
  - 左侧上传区
  - 右侧文档列表区
- 前端代码仍然保持分文件结构：
  - `frontend/index.html`
  - `frontend/style.css`
  - `frontend/script.js`

### 2.6 管理端文档能力

- 管理员可上传文档
- 查看已上传文档列表
- 删除指定文档
- 文档上传后会进入知识库检索链路

---

## 3. 当前大模型可调用的 Tools

模型当前可直接调用 5 个工具，定义在 `backend/tools.py`，注册位置在 `backend/agent.py`。

### 3.1 `get_current_weather`

- 作用：查询天气
- 数据源：高德天气接口
- 典型用途：查询城市当前天气或天气预报
- 依赖环境变量：
  - `AMAP_WEATHER_API`
  - `AMAP_API_KEY`

### 3.2 `search_knowledge_base`

- 作用：搜索本地知识库
- 数据源：本地上传并索引后的文档
- 典型用途：回答“知识库文档里怎么写”“某份资料里提到了什么”

### 3.3 `search_web`

- 作用：联网搜索公开网页信息
- 数据源：Tavily
- 典型用途：
  - 搜索最新公开信息
  - 搜索外部事实
  - 找网页入口
- 依赖环境变量：
  - `TAVILY_API_KEY`

### 3.4 `get_latest_news`

- 作用：获取最新新闻头条
- 数据源：NewsAPI
- 支持参数：
  - `topic`
  - `country`
  - `category`
  - `max_results`
- 典型用途：
  - 查询某个主题的最近新闻
  - 查询某国家头条
  - 查询科技 / 商业 / 体育等分类新闻
- 依赖环境变量：
  - `NEWSAPI_KEY`
- 备注：
  - 免费计划通常有请求数限制
  - 免费计划数据可能有延迟，不一定严格实时

### 3.5 `read_webpage`

- 作用：读取网页正文并返回清洗后的内容
- 数据源：Firecrawl
- 典型用途：
  - 用户直接给 URL，让模型阅读网页
  - 先 `search_web` 或 `get_latest_news`，再深读某一条结果
- 依赖环境变量：
  - `FIRECRAWL_API_KEY`

---

## 4. 一个容易混淆的点

聊天附件不是 Tool。

也就是说：

- 用户上传附件后，不会走模型的 tool calling
- 附件会先被后端提取文本
- 然后作为用户消息的一部分直接交给模型

所以项目里目前有两类能力来源：

- Tool：模型主动调用的外部能力
- Attachment：用户主动上传的上下文材料

---

## 5. 关键目录结构

### 根目录

- `backend/`：后端主代码
- `frontend/`：前端静态页面
- `data/`：本地文档、BM25 状态等数据
- `volumes/`：Docker 持久化数据
- `docker-compose.yml`：本地依赖服务编排
- `.env`：运行配置

### 后端核心文件

- `backend/app.py`
  - FastAPI 入口
  - 挂载 API 与前端静态资源

- `backend/api.py`
  - 登录注册
  - 聊天接口
  - 流式聊天接口
  - 会话接口
  - 文档上传、列表、删除接口

- `backend/agent.py`
  - Agent 初始化
  - 工具注册
  - 普通聊天 / 流式聊天主流程
  - 会话持久化

- `backend/tools.py`
  - 大模型可调用工具定义

- `backend/chat_attachments.py`
  - 聊天附件解析与拼装

- `backend/rag_pipeline.py`
  - 本地知识库检索主链路

### 前端核心文件

- `frontend/index.html`
  - 页面结构

- `frontend/style.css`
  - 页面样式

- `frontend/script.js`
  - Vue 逻辑
  - 聊天、会话、附件、流式事件处理

---

## 6. 运行依赖

项目当前依赖这些核心服务：

- PostgreSQL：存用户、会话、消息、部分结构化数据
- Redis：缓存会话与消息
- Milvus：向量检索
- MinIO / etcd：Milvus 配套依赖
- Attu：Milvus 可视化管理

这些服务在 `docker-compose.yml` 里已经配置好。

---

## 7. 当前项目定位

这个项目已经不是一个简单聊天页，而是一个：

- 带登录权限的 AI 聊天系统
- 带本地知识库问答的 RAG 系统
- 带联网搜索、新闻检索、网页阅读能力的 Tool-Calling 系统
- 带聊天附件理解能力的多上下文问答系统
- 带管理员文档管理页面的知识库应用

如果后续继续扩展，比较自然的方向有：

- 增加更多外部 tools
- 优化工具触发策略
- 增加附件 OCR
- 增加更细的消息调试 / 审计面板
- 继续增强前端可视化与后台管理能力

<div align="center">

# ⚖️ 律枢 AI / LexHub AI

**让每一个法律判断，都有据可循。**

智能体驱动的法律咨询与法律服务工作台  
**中文品牌：律枢 AI · 英文品牌：LexHub AI · 助手：小律**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg)](https://fastapi.tiangolo.com/)
[![Vue](https://img.shields.io/badge/Vue-3.5-42b883.svg)](https://vuejs.org/)
[![Vite](https://img.shields.io/badge/Vite-8.x-646cff.svg)](https://vite.dev/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2.6-1c3c3c.svg)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/RAG-ChromaDB-ff6b6b.svg)](https://www.trychroma.com/)

</div>

---

## 目录

- [项目演示](#项目演示)
  - [演示视频](#演示视频)
- [项目简介](#项目简介)
- [核心能力](#核心能力)
- [系统架构](#系统架构)
- [Agent Harness](#agent-harness)
- [知识库、记忆与引用核验](#知识库记忆与引用核验)
- [技术栈](#技术栈)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [演示流程](#演示流程)
- [API 概览](#api-概览)
- [项目结构](#项目结构)
- [安全设计](#安全设计)
- [测试](#测试)
- [当前边界](#当前边界)

---

## 项目演示

### 演示视频

[![播放完整功能演示视频](assets/readme/demo-poster.png)](assets/readme/demo.mp4)

- **完整版：** [MP4](assets/readme/demo.mp4) · [WebM](assets/readme/demo.webm)（约 2 分钟，覆盖全部 15 个功能模块）
- **速览版：** [MP4](assets/readme/demo-quick.mp4) · [WebM](assets/readme/demo-quick.webm)（约 30 秒）

> 视频为实际运行界面的无声屏幕演示，带片头、片尾和场景字幕。聊天区使用 markdown-it + DOMPurify 渲染 Markdown 标题、列表、引用和表格，视频中直接展示了表格渲染效果，不再要求模型回避 Markdown。

完整版演示流程：

登录与工作台 → 法律咨询 → 劳动纠纷维权 → 企业合规检查 → 婚姻与财产分割 → 文书解读 → 合同审查 → 合同对比 → 合同起草 → 智能校对 → 文书生成 → 案件管理 → 账户设置 → 执行追踪 → API 统计。

### 界面截图

以下截图来自本机实际运行的 **律枢 AI** 实例，接口连接本地 FastAPI 服务，使用演示账号与样例数据。

### 登录与工作台

| 登录页 | 工作台 |
| --- | --- |
| ![登录页](assets/readme/01-login.png) | ![工作台](assets/readme/02-dashboard.png) |

登录后进入统一工作台，可以从法律咨询、合同审查、合同起草、文书生成、案件管理等入口进入各业务模块；也可以直接进入劳动纠纷、企业合规、婚姻与财产分割三个垂直场景。

### 法律咨询：检索、回答、引用核验

![法律咨询](assets/readme/03-legal-chat.png)

咨询流程不是简单的单轮问答：

1. 判断问题是否需要法律检索；
2. 必要时先进行法条/案例预检索；
3. Agent 按需调用法规检索、法条详情、案例检索等工具；
4. 服务端收集证据并做引用核验；
5. 根据证据质量给出风险提示或拒答；
6. 通过 SSE 流式返回答案、引用列表和执行状态。

演示中的实际回答摘录：

> 根据《中华人民共和国劳动合同法》第八十二条，用人单位自用工之日起超过一个月不满一年未与劳动者订立书面劳动合同的，应当向劳动者每月支付二倍的工资……
>
> **参考法条**
> - 《中华人民共和国劳动合同法》第八十二条（已核验，来源：local）
> - 《中华人民共和国劳动合同法》第十一条（已核验，来源：local）
> - 《中华人民共和国劳动合同法》第十八条（已核验，来源：local）
> - 《中华人民共和国劳动合同法》第八十七条（已核验，来源：local）
> - 《中华人民共和国劳动合同法》第三十一条（已核验，来源：local）

### 合同审查、合同起草与案件管理

| 合同审查 | 合同起草 | 案件管理 |
| --- | --- | --- |
| ![合同审查](assets/readme/04-contract-review.png) | ![合同起草](assets/readme/05-contract-draft.png) | ![案件管理](assets/readme/06-cases.png) |

- **合同审查**：支持上传 Word/PDF 文件或粘贴合同文本，提供单 Agent 审查和多 Agent 协作审查。
- **合同起草**：提供 45 个合同模板、6 个合同分类，支持模板检索、要素填写和 AI 生成合同文本。
- **案件管理**：创建案件档案、维护案件状态，并可按案件内容搜索相似案例。

---

## 项目简介

律枢 AI 是一个面向中国法律场景的 **AI 法律工作台**。项目覆盖：

- 法律咨询与垂直场景咨询
- 合同审查、合同对比、合同起草
- 法律文书生成、文书解读、智能校对
- 案件档案与相似案例检索
- 本地知识库检索与得理法律数据 API 联合检索
- 多轮会话记忆与长期用户画像
- 执行追踪、引用核验和人工确认能力

后端使用 FastAPI，前端使用 Vue 3 + Vite。Agent 侧基于 LangChain，通过统一的 Agent Harness 管理工具注册、权限、执行预算、熔断、重试、人工确认、引用收集和 Trace。

项目当前定位是 **可运行、可演示、可持续开发的工程版本**，适合本地启动和功能验证。

---

## 核心能力

| 能力 | 当前实现 |
| --- | --- |
| 法律咨询 | 统一法律 Agent + 劳动纠纷、企业合规、婚姻与财产分割垂直 Skill；SSE 流式输出 |
| 合同审查 | 单 Agent 审查；Planner → Executor → Reviewer 多 Agent 协作审查 |
| 合同对比 | 上传两份合同，输出差异、风险说明与历史记录 |
| 合同起草 | 45 个合同模板；大纲生成、合同生成、字段提取与缺失追问 |
| 法律文书生成 | 40 个法律文书模板；大纲、正文生成、质量检查 |
| 文书解读 | 识别文书类型、当事人、关键条款、权利义务、风险、期限与法条术语 |
| 智能校对 | 语法、拼写、标点、流畅度、措辞问题识别 |
| 案件管理 | 案件创建、编辑、删除、列表查询、相似案例搜索 |
| 检索增强 | 本地 Chroma 向量检索；支持 BM25 / RRF 混合检索策略与查询改写 |
| 外部法律数据 | 得理 MCP 法律检索、法条详情和案例检索；本地结果优先 |
| 记忆 | 工作记忆、会话记忆、长期记忆；长期事实与情景记忆持久化到 SQLite |
| 执行治理 | 步数/时间/token 预算、重复调用检测、无进展检测、工具熔断、超时与重试 |
| 引用处理 | 自动收集工具返回法条，核验本地法条库，并在答案后附加参考法条 |
| 人机协作 | 高风险工具通过 `HITL_TOOLS` 配置人工确认流程 |
| 执行追踪 | 记录 Agent 执行步骤，持久化到 SQLite，供管理员回放 |
| 用户体系 | JWT 登录；默认所有 `/api` 接口除登录/注册外都需要认证 |
| 用户配置 | 每个用户可独立配置 LLM 厂商、模型和 API Key；Key 加密保存且不回显 |

---

## 系统架构

```mermaid
flowchart TB
    subgraph Browser["Vue 3 Frontend"]
        UI["工作台 / 法律咨询 / 合同 / 文书 / 案件"]
        SSE["SSE 流式渲染"]
    end

    subgraph Backend["FastAPI Backend"]
        AUTH["认证与用户配置"]
        API["业务路由"]
        AGENTS["Agent + Skills"]
        HARNESS["Agent Harness"]
        TOOLS["工具服务"]
        MEM["Memory"]
        KB["本地知识库"]
        TRACE["Trace / HITL"]
    end

    subgraph Data["数据与外部服务"]
        MYSQL[("MySQL / 内存模式")]
        SQLITE[("SQLite")]
        CHROMA[("ChromaDB")]
        DELI["得理法律 API / MCP"]
        LLM["LLM Providers"]
    end

    UI --> API
    API --> AUTH
    API --> AGENTS
    API --> TRACE
    AGENTS --> HARNESS
    HARNESS --> TOOLS
    TOOLS --> KB
    TOOLS --> DELI
    AGENTS --> MEM
    AGENTS --> LLM
    MEM --> SQLITE
    KB --> CHROMA
    AUTH --> MYSQL
    TRACE --> SQLITE
    UI --> SSE
    SSE --> API
```

### Agent 执行链

```text
用户问题
  → 意图识别（规则优先，可选 LLM 增强）
  → 必要时预检索（search_law / search_case）
  → BaseAgent 构建上下文与记忆
  → AgentExecutor 决定是否调用工具
  → ToolService 执行权限检查、超时、重试、熔断和结果结构化
  → 收集法条证据与引用
  → 引用核验 / 拒答评估
  → SSE 流式返回答案
  → 写入会话记忆和 Trace
```

---

## Agent Harness

`backend/harness/` 是项目的执行治理层，主要模块如下：

| 模块 | 职责 |
| --- | --- |
| `registry.py` | 注册工具、包装工具、按 Agent 返回可用工具 |
| `permission.py` | 每个 Agent 的工具白名单、高风险工具配置 |
| `tool_service.py` | 统一工具执行入口：参数校验、权限、预算、熔断、HITL、重试、结果压缩与引用记录 |
| `tool_wrapper.py` | 将执行服务适配为 LangChain 工具 |
| `tool_errors.py` | 结构化工具错误类型：鉴权、限流、上游错误、参数错误、未配置等 |
| `tool_access.py` | 通过 ContextVar 传递当前 Agent 身份 |
| `run_guard.py` | 单次运行的步数、时间、token 预算，以及循环/无进展检测 |
| `breaker.py` | 按工具维度的熔断器，支持 CLOSED / OPEN / HALF_OPEN 状态 |
| `hitl.py` | 高风险工具的两阶段人工确认：pending → approved → consumed |
| `trace.py` / `trace_store.py` | 内存 Trace + SQLite 持久化 |
| `intent.py` | 规则优先的意图分类，以及可选 LLM 分类和预检索决策 |
| `citation.py` | 收集工具返回法条、去重、本地核验与 Markdown 渲染 |
| `abstain.py` | 证据不足、核验率低或相似度低时的风险提示与拒答 |
| `spans.py` | 多 Agent 协作审查中的 Span 耗时和 token 归因 |
| `warmup.py` | 启动时后台预热本地检索、MCP 会话与可选外部缓存 |

> 当前执行追踪和得理 API 统计仅管理员可见。管理员邮箱通过 `ADMIN_EMAILS` 配置，管理员账号需要先通过可信流程预置，不能使用管理员保留邮箱自助注册。

---

## 知识库、记忆与引用核验

### 本地知识库

- 使用 ChromaDB 保存法规向量索引；
- 检索层支持向量、BM25 和 RRF 混合策略；
- 支持查询改写、法规/案例检索、法条详情获取；
- 本地结果不足时可调用得理法律 API / MCP 补充；
- 得理结果可缓存回本地知识库；
- 向量模型与知识库语料由本地环境配置，**体积较大的模型和向量数据不随 Git 源码仓库分发**。

### Memory

- **工作记忆**：当前请求中的对话上下文、摘要与召回信息；
- **会话记忆**：按 `session_id` 保存消息与滚动摘要；
- **长期记忆**：按用户保存事实、情景和用户画像；
- 记忆存储使用 SQLite 文件；
- 未登录用户按会话隔离；登录用户按账号隔离，并跨会话共享长期记忆。

### 引用与拒答

- 工具返回的 `items` 会进入引用收集器；
- 回答结束后对本地法条做存在性核验；
- 引用数量、核验比例、最高相似度会进入拒答评估；
- 检索结果不足时，回答前可直接拒答，回答后则追加风险提示。

---

## 技术栈

### 后端

| 技术 | 用途 |
| --- | --- |
| Python 3.10+ | 后端运行时 |
| FastAPI 0.111 | REST API、SSE、Swagger |
| Uvicorn | ASGI 服务 |
| LangChain 0.2.6 / langchain-openai | LLM 调用、Agent、工具适配 |
| Pydantic 2 | 请求和响应模型 |
| aiomysql | 可选 MySQL 用户库 |
| SQLite | 记忆、Trace、HITL 本地持久化 |
| ChromaDB | 本地法规向量检索 |
| httpx / urllib | 外部 API 调用 |
| cryptography | 用户 LLM API Key 加密存储 |
| python-jose | JWT |
| pypdf / python-docx | 文档文本解析 |

### 前端

| 技术 | 用途 |
| --- | --- |
| Vue 3 + Composition API | 页面与交互 |
| Vite | 开发与构建 |
| Pinia | 认证状态 |
| Tailwind CSS 4 | 样式 |
| markdown-it + DOMPurify | 聊天区 Markdown 渲染与 HTML 清洗 |
| SSE / Fetch | 流式咨询输出 |
| TypeScript | 部分 API 与工具代码的类型约束 |

### LLM 与法律数据

- 支持 DashScope、DeepSeek、OpenAI、智谱、Moonshot、MiniMax、Anthropic、Google、腾讯混元等 OpenAI 兼容或原生厂商配置；
- 支持本地知识库 + 得理法律数据的联合检索；
- 支持用户账号级 LLM 配置。

---

## 快速开始

### 环境要求

- Python 3.10+
- Node.js 20.19+ 或 22.12+
- npm
- 可选 MySQL 8.0+；不配置时使用进程内存模式
- 可选本地向量模型与法律语料，用于本地 RAG 演示
- 一份可用的 LLM API Key

### 1. 获取代码

当前私有仓库：

```bash
git clone https://github.com/hjp0625/LexHub.git
cd LexHub
```

### 2. 安装后端依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
```

### 3. 配置环境变量

```powershell
Copy-Item backend\.env.example backend\.env
```

至少配置：

- `LLM_PROVIDER`、`LLM_MODEL_NAME`
- 对应厂商的 API Key
- `SECRET_KEY`
- `API_KEY_ENCRYPTION_KEY`

如果需要外部法规和案例检索，再配置：

- `DELI_API_KEY`，或 `DELI_APPID` + `DELI_SECRET`

如果需要登录和执行追踪页面，建议同时配置 MySQL 和 `ADMIN_EMAILS`。

### 4. 启动后端

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

启动后可访问：

- API 根路径：`http://127.0.0.1:8000/`
- 健康检查：`http://127.0.0.1:8000/health`
- Swagger：`http://127.0.0.1:8000/docs`

### 5. 启动前端

打开第二个终端：

```powershell
cd vue-project
npm install
npm run dev
```

打开：

```text
http://127.0.0.1:5173
```

### 6. 注册与使用

1. 在登录页点击“立即注册”，填写姓名、邮箱和密码；
2. 密码至少 8 位；
3. 注册后登录；
4. 如果平台已经配置了默认 LLM Key，可以直接开始咨询；
5. 也可以在“账户设置”中配置个人 LLM 厂商、模型和 API Key。

> 当前没有默认演示账号。首次运行需要自行注册。未配置 MySQL 时，账号保存在进程内存中，重启后端后需要重新注册。

---

## 配置说明

`backend/.env` 是根据环境变化的本地配置，不会提交到 Git。常用配置：

```env
APP_ENV=development

LLM_PROVIDER=deepseek
LLM_MODEL_NAME=deepseek-chat
DEEPSEEK_API_KEY=

SECRET_KEY=
API_KEY_ENCRYPTION_KEY=
ACCESS_TOKEN_EXPIRE_MINUTES=1440

DELI_API_KEY=
DELI_APPID=
DELI_SECRET=

ADMIN_EMAILS=
BACKEND_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173

BACKEND_PORT=8000

DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=
DB_NAME=lax_user_db
```

### 生产环境启动校验

当 `APP_ENV=production` 时，服务启动会强制检查：

- `SECRET_KEY` 必须是至少 32 字符的随机值；
- `API_KEY_ENCRYPTION_KEY` 必须存在；
- `BACKEND_CORS_ORIGINS` 必须显式配置且不能是 `*`。

### 用户 API Key 与加密密钥

- 用户在“账户设置”中填写的 API Key 使用 Fernet 加密后保存；
- 接口只返回脱敏后的 Key，不返回明文；
- `API_KEY_ENCRYPTION_KEY` 一旦用于加密数据，后续不要随意更换，否则已有 Key 将无法解密；
- 修改密码或退出登录会使该账号之前签发的全部令牌失效。

---

## 演示流程

### 演示一：法律咨询

1. 登录后点击左侧“法律咨询”；
2. 输入问题，例如：
   > 请用 Markdown 输出一份劳动合同法律分析：包含标题、法律依据、风险提示，并用三列表格对比未签合同、拖欠工资和违法解除的法律后果。
3. 页面会以流式方式显示回答；
4. 回答末尾显示检索到的参考法条和本地核验状态；
5. 本轮对话会写入会话记忆，并在管理员视图中生成执行 Trace。

### 演示二：合同审查

1. 点击“合同审查”；
2. 上传 Word/PDF，或直接粘贴合同文本；
3. 提交审查；
4. 查看风险条款、缺失条款、修改建议和综合评分；
5. 也可以切换到“多 Agent 协作审查”，查看审查维度的并行执行和降级信息。

### 演示三：合同起草

1. 点击“合同起草”；
2. 在 45 个模板中搜索或按分类筛选；
3. 选择模板，填写合同要素；
4. 生成大纲，再生成合同文本；
5. 也可以保存自己的用户模板。

### 演示四：法律文书

1. 选择“文书生成”或“文书解读”；
2. 选择文书模板或上传已有文书；
3. 生成大纲、正文、解读结果或质量检查结果。

### 演示五：案件管理

1. 点击“案件管理”；
2. 新建案件，填写案件类型、当事人和案情描述；
3. 在案件列表中查看状态；
4. 点击“搜索相似案例”进行案例检索。

---

## API 概览

后端目前提供 **70+ 个 `/api` 路由**。除登录和注册外，所有 `/api` 请求都需要：

```http
Authorization: Bearer <access_token>
```

主要接口分组：

| 前缀 | 功能 |
| --- | --- |
| `/api/auth` | 注册、登录、当前用户、修改密码、退出 |
| `/api/chat` | 统一法律咨询 SSE 接口 |
| `/api/agent` | 统一法律 Agent、垂直场景 Agent、HITL 确认 |
| `/api/contract` | 合同审查、协作审查、审查统计 |
| `/api/contract-draft` | 合同模板、大纲、生成、用户模板 |
| `/api/contract-compare` | 合同对比、历史记录 |
| `/api/docgen-v2` | 文书模板、大纲、生成、质量检查 |
| `/api/doc-interpret` | 文书解读、历史记录 |
| `/api/proofread` | 文档校对、文本校对、历史记录 |
| `/api/cases` | 案件 CRUD、相似案例搜索 |
| `/api/memory` | 记忆查看、删除和清空 |
| `/api/account` | LLM 厂商、账户配置、Key 校验 |
| `/api/nlu` | 字段提取、缺失字段追问 |
| `/api/trace` | 执行追踪、得理统计和缓存管理（管理员） |

### 请求示例

登录：

```bash
curl -X POST http://127.0.0.1:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d "{\"email\":\"you@example.com\",\"password\":\"your-password\"}"
```

登录成功后，将返回的 `access_token` 放入后续请求：

```bash
curl http://127.0.0.1:8000/api/auth/me \
  -H "Authorization: Bearer <access_token>"
```

---

## 项目结构

```text
LexHub/
├── backend/
│   ├── agents/                # 通用 Agent、合同/文书/校对 Agent、模板
│   ├── harness/               # Agent Harness：工具、预算、熔断、HITL、Trace、引用
│   ├── knowledge/             # 本地知识库、检索、索引构建、知识库评估脚本
│   ├── memory/                # 工作/会话/长期记忆与 SQLite 存储
│   ├── migrations/            # 数据库迁移脚本
│   ├── models/                # Pydantic 请求和响应模型
│   ├── routers/               # FastAPI 路由
│   ├── skills/                # 领域 Skill 提示词
│   ├── tests/                 # 可直接运行的回归测试脚本
│   ├── tools/                 # 法规、案例、知识库、NLU、OCR 等工具
│   ├── workflows/             # 多 Agent 协作审查流程
│   ├── utils/                 # 公共工具
│   ├── main.py                # FastAPI 入口
│   ├── config.py              # 配置与 LLM 工厂
│   ├── database.py            # MySQL 连接与表初始化
│   ├── security.py            # JWT 签发与校验
│   ├── llm_context.py         # 认证边界与请求级 LLM 配置上下文
│   └── user_llm_config.py     # 用户 API Key 加密存储
├── vue-project/
│   ├── src/                   # Vue 前端源码
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts
├── assets/readme/             # 本 README 使用的演示截图
└── README-LexHub.md           # 当前文档
```

---

## 安全设计

- 除登录、注册外，所有 `/api` 接口默认要求 Bearer Token；
- JWT 校验会同时检查用户是否有效和会话版本；
- 修改密码和退出登录会递增会话版本，使旧令牌失效；
- 原来的无验证邮箱密码重置接口已移除，只保留需要当前密码的修改密码接口；
- 案件、校对历史、文书解读历史、合同对比历史和用户模板按用户隔离；
- 执行追踪和平台 API 统计仅管理员可访问；
- 用户 LLM API Key 加密存储，不在接口中回显；
- CORS 允许来源通过环境变量配置；
- 外部 HTTP 请求恢复 TLS 证书校验。

---

## 测试

仓库中提供了一组可直接用 Python 运行的测试脚本，不依赖 pytest：

```powershell
cd backend
..\.venv\Scripts\python.exe tests\test_security_p0.py
..\.venv\Scripts\python.exe tests\test_p2_breaker_hitl.py
..\.venv\Scripts\python.exe tests\test_memory.py
```

其他可运行的测试脚本位于 `backend/tests/`，覆盖：

- Agent 工具权限与调用观测
- 超时、重试、结构化工具结果
- 熔断与 HITL
- 意图识别
- 引用核验与拒答
- 本地检索与 Rerank
- Span/token 归因
- 记忆系统
- 启动预热

前端目前可通过以下命令验证运行包：

```powershell
cd vue-project
npm run build-only
```

---

## 当前边界

- 当前没有公开的在线演示地址，演示方式为本地启动前端和后端。
- 没有邮箱验证、MFA；忘记密码目前需要接入邮件/短信一次性令牌后再开放。
- 没有配置 MySQL 时，用户账号使用内存模式，重启后端会丢失；案件、历史记录和用户自建模板目前也主要保存在进程内存中。
- 执行追踪和 API 统计默认只对管理员开放，需要先配置 `ADMIN_EMAILS` 并预置管理员账号。
- 本地大型向量模型、Chroma 索引和法律语料不随 Git 仓库分发，需要根据 `backend/knowledge/` 下的导入和建库脚本自行准备。
- 当前前端主要用于本地开发与演示，完整生产构建、监控告警、限流配额和自动化发布流水线仍需继续完善。
- 法律回答属于辅助性信息，不能替代律师基于完整材料出具的正式法律意见。

---

<p align="center">
  <sub>律枢 AI · LexHub AI</sub><br>
  <sub>让每一个法律判断，都有据可循。</sub>
</p>

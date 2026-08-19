# ServiceBot 项目结构文档

> 智能客服工单处理 Agent —— 基于 LangGraph 的分层架构设计蓝图
>
> 本文档定义项目的目标目录结构、各模块职责、依赖规则与核心数据流，
> 同时给出从当前"平铺结构"迁移到目标结构的对照表。

---

## 目录

1. [项目定位](#1-项目定位)
2. [总体架构](#2-总体架构)
3. [目标目录结构](#3-目标目录结构)
4. [各模块职责详解](#4-各模块职责详解)
5. [依赖规则](#5-依赖规则)
6. [核心数据流](#6-核心数据流)
7. [工单状态机](#7-工单状态机)
8. [关键设计决策](#8-关键设计决策)
9. [现有文件迁移映射](#9-现有文件迁移映射)
10. [配置说明](#10-配置说明)
11. [扩展路线](#11-扩展路线)

---

## 1. 项目定位

模拟企业客服场景的智能工单处理 Agent，单轮输入即可完成：

| 能力 | 实现方式 |
|------|----------|
| 意图分类 | LLM 结构化输出：咨询 / 投诉 / 建议 + 置信度 + 严重度 |
| 实体提取 | 订单号、商品、问题描述、联系方式（Pydantic 契约） |
| RAG 检索 | ChromaDB 向量检索（bge-m3/智谱 embedding-3）+ TF-IDF 自动降级兜底，回复基于真实知识 |
| 工单管理 | SQLite 存储，完整状态机流转 |
| 人工兜底 (HITL) | LangGraph 原生 `interrupt` / `Command(resume=...)` 暂停与恢复 |
| 评测体系 | 标注样本集，量化意图准确率 / 转人工 P-R-F1 / 抽取准确率 |
| 双界面 | CLI 多轮对话 + Streamlit Web UI |
| 模型可切换 | OpenAI 兼容 API（智谱 / DeepSeek / OpenAI）⇄ 本地 Ollama |

---

## 2. 总体架构

### 2.1 工作流拓扑

```
用户输入
   │
   ▼
 LangGraph 工作流（带 checkpointer，支持中断/恢复）
   classify_intent → extract_entities → create_ticket → route(条件边)
        ├─ auto   → generate_reply(RAG 检索知识库) ─┐
        └─ human  → human_handoff(interrupt 暂停)   ─┤  真人回复后 resume
                                                      ▼
                                                 finalize(更新工单) → END
```

### 2.2 分层视图

```
┌─────────────────────────────────────────────────┐
│  接口层 (interfaces/)   cli.py · app.py          │  与用户/真人客服交互
├─────────────────────────────────────────────────┤
│  运行时层 (runtime/)    session.py               │  封装 interrupt/resume 两段式
├─────────────────────────────────────────────────┤
│  Agent 层 (agent/)      graph · nodes · state    │  LangGraph 编排与业务节点
│                         prompts                  │
├──────────────────────┬──────────────────────────┤
│  领域层 (ticketing/)  │  知识层 (knowledge/)      │  工单 CRUD/状态机 │ RAG 检索
├──────────────────────┴──────────────────────────┤
│  基础设施层 (llm/ · config)                      │  模型工厂 · 配置加载
└─────────────────────────────────────────────────┘
        评测 (evaluation/) 与测试 (tests/) 横切于所有层之外
```

**分层原则：只允许上层依赖下层，禁止反向依赖、禁止跨层跳跃依赖。**

---

## 3. 目标目录结构

```
ServiceBot/
├── README.md                        # 项目门面：快速开始 + 评测结果 + 演示话术
├── requirements.txt                 # 依赖清单
├── .env                             # 本地配置（不入库）
├── .env.example                     # 配置模板（入库）
├── .gitignore
│
├── docs/                            # 📚 项目文档
│   ├── PROJECT_STRUCTURE.md         # 本文档：结构蓝图与迁移指南
│   ├── ARCHITECTURE.md              # （可选）架构决策记录 ADR
│   └── EVALUATION.md                # （可选）评测方法论与结果
│
├── src/
│   └── servicebot/                  # 🎯 核心包（src layout，避免安装歧义）
│       ├── __init__.py
│       │
│       ├── config.py                # ⚙️ 配置加载（.env → settings 单例）
│       │
│       ├── llm/                     # 🔌 基础设施：模型访问层
│       │   ├── __init__.py
│       │   ├── factory.py           #    LLM provider 切换（OpenAI兼容 / Ollama）
│       │   ├── embeddings.py        #    嵌入模型工厂（RAG 用，provider 切换同 factory）
│       │   └── structured.py        #    手动 JSON 结构化输出（解析+校验+重试）
│       │
│       ├── agent/                   # 🤖 Agent 核心：LangGraph 编排
│       │   ├── __init__.py
│       │   ├── state.py             #    AgentState + Pydantic 输出契约
│       │   ├── prompts.py           #    各节点 prompt 模板
│       │   ├── nodes.py             #    节点函数（分类/提取/建单/路由/回复/人工/收尾）
│       │   └── graph.py             #    StateGraph 组装 + checkpointer
│       │
│       ├── ticketing/               # 🗂️ 领域层：工单管理
│       │   ├── __init__.py
│       │   └── repository.py        #    SQLite 建表/种子/CRUD/状态流转
│       │
│       ├── knowledge/               # 📚 知识层：RAG
│       │   ├── __init__.py
│       │   ├── corpus.py            #    知识库内容（FAQ/政策）
│       │   ├── vector_store.py      #    ChromaRetriever（ChromaDB 持久化+幂等入库）
│       │   └── retriever.py         #    检索调度器（RAG_PROVIDER: auto/vector/tfidf）
│       │                            #    含 TfidfRetriever（jieba+余弦，离线兜底）
│       │
│       └── runtime/                 # ▶️ 运行时层：会话管理
│           ├── __init__.py
│           └── session.py           #    start_turn / resume 两段式封装
│
├── interfaces/                      # 💻 接口层：与人的交互入口
│   ├── cli.py                       #    CLI 入口（多轮对话 + 斜杠命令）
│   └── app.py                       #    Streamlit Web UI（聊天 + 工单面板）
│
├── evaluation/                      # 📊 评测（横切，只依赖 src 包的公开接口）
│   ├── evaluate.py                  #    评测脚本（准确率/P-R-F1）
│   └── cases.json                   #    标注样本集（60 条：意图×严重度×规则边界×鲁棒性）
│
├── tests/                           # 🧪 单元/集成测试
│   ├── test_structured.py           #    JSON 提取与校验的纯函数测试
│   ├── test_retriever.py            #    TF-IDF 检索相关性冒烟测试
│   ├── test_vector_store.py         #    向量检索测试（FakeEmbeddings 注入真实 ChromaDB）
│   ├── test_routing.py              #    转人工规则的确定性测试（不调 LLM）
│   └── test_graph.py                #    图集成测试（mock LLM）
│
├── scripts/                         # 🔧 运维小脚本
│   ├── reset_db.py                  #    重建数据库/种子数据
│   └── build_kb.py                  #    知识库向量入库（幂等，语料/模型未变则跳过）
│
└── var/                             # 📦 运行时产物（不入库）
    ├── tickets.db                   #    SQLite 工单库（DB_PATH 指向此处）
    └── vector_db/                   #    ChromaDB 向量库（VECTOR_DB_PATH 指向此处）
```

### 结构设计要点

| 决策 | 理由 |
|------|------|
| **src layout**（`src/servicebot/`） | 根目录保持干净；测试/评测强制以"已安装包"方式导入，避免平铺结构下 `import config` 这类顶层模块名冲突 |
| **按职责分包，不按技术分包** | `agent/` `ticketing/` `knowledge/` 各自内聚一个业务能力，未来替换实现（如 SQLite→Postgres、TF-IDF→向量检索）只动一个包 |
| **接口层独立于核心包** | CLI 与 Web UI 只是同一 runtime 的两张皮，加新界面（如 FastAPI）零侵入 |
| **评测独立成顶层目录** | 评测是横切关注点，只消费 `src` 的公开接口，保证"被测物=被部署物" |
| **运行时产物进 `var/`** | `tickets.db` 等生成文件与源码分离，`.gitignore` 一行覆盖 |

---

## 4. 各模块职责详解

### 4.1 `src/servicebot/config.py` — 配置中心

集中读取 `.env`，产出全局单例 `settings`，其他模块**只从这里取配置**。

```python
settings.provider              # "openai" | "ollama"（可运行时赋值热切换）
settings.openai_api_key / openai_base_url / openai_model
settings.ollama_base_url / ollama_model
settings.db_path               # 默认 var/tickets.db
settings.confidence_threshold  # 路由用置信度阈值，默认 0.6
settings.checkpoint_db_path    # 默认 var/checkpoints.db（LangGraph 检查点库）
settings.log_dir / log_level   # 默认 var/logs / INFO（结构化日志）
```

> LangSmith 追踪不走 Settings：它是 langsmith 的原生配置面，
> 直接读 .env 的 `LANGSMITH_*` 环境变量（运行期动态读取），未设置即完全关闭。

### 4.1b `src/servicebot/observability.py` — 可观测性

| 组件 | 职责 |
|------|------|
| `setup_logging()` / `get_logger()` | JSON Lines 文件日志（`var/logs/servicebot.jsonl`，10MB 轮转），控制台仅 WARNING |
| `log_event(logger, event, **fields)` | 写一条结构化记录（event 名 + 任意字段并入 JSON） |
| `CallLogHandler` | langchain callback：记录 LLM 调用（模型/耗时/token/摘要）与图节点耗时，按 run_id 去重 |
| `get_callback_handler()` | 共享单例，挂两处：`llm.factory` 构建模型时 + `runtime.session._config()`（图 config），双发事件靠同一实例去重 |

记录的事件：`turn_start` / `resume` / `turn_end`（轮次边界，含 thread_id/入口/单号/状态）、
`llm_start` / `llm_end` / `llm_error`、`chain_end`（图与节点耗时）、`rag_fallback`（RAG 降级）。
LangSmith 云端追踪由 `LANGSMITH_*` 环境变量开启，`_config()` 附带的 metadata/tags
（thread_id、provider、model、source）供 trace 过滤。

### 4.2 `src/servicebot/llm/` — 模型访问层

| 文件 | 职责 | 关键接口 |
|------|------|----------|
| `factory.py` | 按 provider 构建 LLM 实例；模型未配置时报清晰错误 | `get_llm(provider=None)` |
| `embeddings.py` | 按配置构建嵌入模型（RAG 向量检索用）：OpenAI 兼容（智谱 embedding-3）/ 本地 Ollama；`model_tag()` 供向量库幂等入库识别模型切换 | `get_embeddings(provider=None)` |
| `structured.py` | 跨模型兼容的结构化输出：schema 注入 prompt → 鲁棒 JSON 提取 → Pydantic 校验 → 失败纠错重试 | `structured_output(schema, system_prompt, user_text, retries=1)` |

> `structured.py` 从 `nodes.py` 中抽出的理由：它是不依赖 LangGraph 的通用能力，
> 单独成模块后可以脱离图做单元测试，也便于其他场景复用。

### 4.3 `src/servicebot/agent/` — Agent 核心（LangGraph）

| 文件 | 职责 |
|------|------|
| `state.py` | `AgentState`（TypedDict，节点间工作内存）+ `IntentResult` / `Entities`（Pydantic 结构化契约，同时用于 checkpoint 序列化注册） |
| `prompts.py` | 意图分类 / 实体提取 / 回复生成三套 prompt 模板，及 `intent_cn()`、`reply_style()` 辅助函数。**prompt 是"代码"，集中管理便于版本对比** |
| `nodes.py` | 七个节点函数 + 路由函数，每个节点只读/写 `AgentState` 的一个子集：`classify_intent` → `extract_entities` → `create_ticket` → `route`（条件边）→ `generate_reply` / `human_handoff` → `finalize` |
| `graph.py` | `build_graph()` 组装 StateGraph、挂条件边、以 `SqliteSaver`（SQLite 持久化）checkpointer 编译；`get_app()` 延迟构建单例、`rebuild()` 支持模型热切换 |

**节点清单与状态读写契约：**

| 节点 | 读 | 写 | 副作用 |
|------|----|----|--------|
| `classify_intent` | `user_input` | `intent`, `needs_human` | — （含赔偿关键词→强制 high 的硬兜底） |
| `extract_entities` | `user_input` | `entities` | — |
| `create_ticket` | `intent`, `entities` | `ticket_no`, `order_ctx`, `status` | DB：建单/回填 |
| `route` | `intent`, `needs_human` | —（返回 `"auto"`/`"human"`） | — |
| `generate_reply` | `intent`, `entities`, `order_ctx`, `user_input` | `reply`, `kb_context` | RAG 检索 |
| `human_handoff` | `intent`, `entities`, `ticket_no` | `reply` | DB：置 `pending_human`；`interrupt()` 暂停图 |
| `finalize` | `ticket_no`, `reply`, `needs_human` | `status` | DB：置 `auto_resolved`/`resolved` |

### 4.4 `src/servicebot/ticketing/` — 工单领域层

`repository.py`：SQLite 访问与状态机守卫，**唯一允许写 `tickets` 表的地方**。

| 接口 | 说明 |
|------|------|
| `init_db()` | 建表 + 订单种子数据 |
| `next_ticket_no()` | 生成单号 `T-YYYYMMDD-XXXX`（线程安全） |
| `fill_ticket(...)` | 回填意图/实体/状态 |
| `update_status(ticket_no, new_status, resolution=None)` | 状态流转（校验合法迁移） |
| `get_ticket()` / `list_tickets()` | 查询（供 CLI/UI 面板） |
| `lookup_order(order_id)` | 订单上下文查询（供回复引用） |

### 4.5 `src/servicebot/knowledge/` — RAG 知识层

| 文件 | 职责 |
|------|------|
| `corpus.py` | 知识库静态内容：FAQ、发票/退换货政策；及订单种子数据 |
| `retriever.py` | 检索调度器：按 `RAG_PROVIDER`（auto / vector / tfidf）构建检索器。auto = 向量库已建则用语义检索，构建或查询失败自动告警并会话级降级 TF-IDF；含 `TfidfRetriever`（jieba 词 + 字符 bigram 混合分词、余弦相似度，离线兜底）。模块级 `retrieve(query, k=3)` 门面，接口收敛为 `retrieve() → list[dict]`，调用方对实现无感知 |
| `vector_store.py` | `ChromaRetriever`：ChromaDB 持久化（`hnsw:space=cosine`）+ 语义嵌入；`ensure_indexed()` 以「语料内容 + 嵌入模型指纹」hash 幂等入库，语料未变或换模型才重嵌入；`retrieve()` 返回契约与 TF-IDF 完全一致（score = 1 − 余弦距离） |

### 4.6 `src/servicebot/runtime/` — 会话运行时

`session.py` 封装 HITL 的两段式执行模型，**屏蔽 interrupt 细节**：

| 接口 | 说明 |
|------|------|
| `start_turn(user_input) → {state, thread_id, handoff}` | 跑一轮；`handoff` 非 None 表示图暂停在人工节点 |
| `resume(thread_id, human_reply) → 同上` | `Command(resume=...)` 恢复执行 |
| `run_turn_sync(user_input, on_handoff)` | CLI 用的同步封装（回调收集真人回复） |

CLI 与 Streamlit 共用这两个入口，差异仅在"怎么收集真人回复"（阻塞输入 vs 页面 rerun）。

### 4.7 `interfaces/` — 接口层

| 文件 | 说明 |
|------|------|
| `cli.py` | 终端多轮对话；斜杠命令 `/list` `/ticket` `/close` `/switch` `/reset` `/quit` |
| `app.py` | Streamlit：聊天区 + 工单面板；利用 `start_turn`/`resume` 分离适配 rerun 模型 |

### 4.8 `evaluation/` — 评测

`evaluate.py` 逐条回放 `cases.json`（60 条标注样本：三类意图×三级严重度的主流组合、
赔偿/隐私/退款纠纷等规则边界、英文/错别字/emoji 等鲁棒性输入），只调用 `agent` 层的
分类/提取/路由逻辑（不跑完整图，评测更快更稳定），输出：

- 意图分类准确率、严重度准确率
- 转人工决策 Precision / Recall / F1（**最关键的安全指标**）
- 订单号抽取准确率

---

## 5. 依赖规则

```
interfaces ──▶ runtime ──▶ agent ──▶ ticketing
    │                        │  │
    │                        │  └──────▶ knowledge ──▶ llm（嵌入模型）
    │                        └─────────▶ llm
    └───────────────────────────────────▶ llm / config
                    所有层 ──▶ config
```

硬性约束（code review 检查项）：

1. **禁止反向依赖**：`agent/` 不得 import `runtime/` 或 `interfaces/`。
2. **禁止跨层跳跃**：`interfaces/` 不得绕过 `runtime/` 直接操作 `agent/graph` 的 interrupt 细节。
3. **单一数据入口**：只有 `ticketing/repository.py` 写工单库；节点通过函数调用而非各自开连接。
4. **LLM 只在 `llm/` 实例化**：节点从 factory 拿实例，不自己 import openai/ollama 客户端。
5. **横切独立**：`evaluation/`、`tests/` 只 import `servicebot` 包的公开接口，不被任何 src 模块反向引用。

---

## 6. 核心数据流

### 6.1 一轮对话的生命周期（自动回复路径）

```
CLI/UI 收集输入
  → runtime.start_turn(user_input)
    → graph: classify_intent（LLM，结构化输出）
    → graph: extract_entities（LLM，结构化输出）
    → graph: create_ticket（DB 建单 + 订单上下文查询）
    → route：needs_human? severity==high? confidence<阈值? → 否
    → graph: generate_reply（RAG 检索 top-2 → LLM 生成回复）
    → graph: finalize（DB 置 auto_resolved）
  ← 返回 state（含 reply / ticket_no / kb_context）
← CLI/UI 渲染回复
```

### 6.2 HITL 人工接管时序

```
Caller                 runtime                graph                  DB
  │ start_turn(input)    │                      │                     │
  │─────────────────────▶│ invoke(initial)      │                     │
  │                      │─────────────────────▶│ classify→…→route=human
  │                      │                      │ human_handoff:      │
  │                      │                      │  update_status ─────▶ pending_human
  │                      │                      │  interrupt(payload) ⏸
  │◀── handoff payload ──│                      │                     │
  │  （展示给真人客服，收集回复）                  │                     │
  │ resume(thread,reply) │                      │                     │
  │─────────────────────▶│ invoke(Command(resume=reply))               │
  │                      │─────────────────────▶│ interrupt 返回真人回复
  │                      │                      │ finalize ──────────▶ resolved
  │◀── final state ──────│                      │                     │
```

**关键点**：checkpointer（`SqliteSaver`，落盘到 var/checkpoints.db）保存了暂停时刻的完整图状态，
`resume` 从断点继续而不是重跑——节点不重复写库（幂等性已在节点侧处理）。

---

## 7. 工单状态机

```
                 ┌────────────────┐
      建单       │                │  自动回复完成
 open ─────────▶ │  in_progress   │ ─────────────▶ auto_resolved ──┐
                 │                │                               │
                 └───────┬────────┘                               ▼
                         │ 触发转人工                        resolved
                         ▼                                        ▲
                 ┌────────────────┐   真人回复（resume）            │
                 │ pending_human  │ ──────────────────────────────┘
                 └────────────────┘
                         │ 人工关闭（CLI /close 等）
                         ▼
                      closed
```

状态迁移由 `ticketing/repository.update_status()` 统一守卫，非法迁移直接拒绝。

**转人工触发条件**（`route` 节点，任一命中即走 HITL）：

1. 模型判定 `needs_human=true`（索赔/法律/数据安全/超纲）
2. `severity == high`
3. `confidence < settings.confidence_threshold`

其中「用户提出**赔偿/索赔 → 严重度一律 high**」是硬性业务规则，双保险实现：
提示词层写明规则 + 代码层关键词硬兜底（`赔偿/索赔/赔款/赔钱/经济补偿/补偿损失`），
弱模型漏判也会被强制拦截。与之镜像的还有一条低风险硬放行：
**纯寒暄（你好/在吗/hi…）→ 强制 confidence≥0.95 / severity=low / needs_human=false**
（模型对空内容输入天然低置信度，曾导致问候语被误转人工）。
**关键决策不全信模型：高风险强制拦截 + 低风险强制自助。**

另一个与路由相关的状态机约束：`route` 可能因「低置信度 / severity=high」在
`needs_human=false` 时也走人工支路，因此 `finalize` 以 `human_handoff` 写入的
`handled_by="human"` 实际路径标记（而非 `needs_human` 标志）决定
`pending_human → resolved` 还是 `in_progress → auto_resolved`。

---

## 8. 关键设计决策

| # | 决策 | 动机 |
|---|------|------|
| 1 | 手动 JSON 结构化输出（schema 注入 + 解析 + Pydantic 校验 + 重试） | `with_structured_output()` 的 json_schema / function_calling / json_mode 分别在 GLM、thinking 模型、弱模型上踩坑；手动方案兼容全部模型 |
| 2 | 原生 HITL：`interrupt()` + checkpointer + `Command(resume=...)` | 暂停/恢复由框架管理，状态不丢；配合两段式 runtime，CLI 与 Web UI 复用同一执行模型 |
| 3 | RAG 分两级：TF-IDF 基线 → 向量检索（ChromaDB + 嵌入），`RAG_PROVIDER=auto` 自动选择与降级 | 先以 jieba+TF-IDF 落地零依赖基线（受限环境可跑）；接入向量库后同一 `retrieve()` 契约零改动切换，嵌入不可用时自动回 TF-IDF 保证可用性 |
| 7 | 向量入库幂等：语料内容 + 嵌入模型指纹 共同参与 hash | 启动/重跑入库脚本不重复调嵌入 API（省费用）；换嵌入模型时旧向量自动作废重嵌入，避免不同模型的向量混入同一空间 |
| 4 | 高风险规则"提示词 + 关键词硬拦截"双保险 | 高风险赔偿诉求绝不能被自动回复；评测转人工 F1=1.00 验证了该设计 |
| 5 | LLM 延迟初始化（首次构建图/热切换时才实例化） | 模型未配置时模块仍可导入，非 LLM 部分可独立测试 |
| 6 | runtime 与展示层解耦（节点不做任何界面输出） | 同一图可挂 CLI / Streamlit / 未来的 API 服务 |

---

## 9. 现有文件迁移映射 ✅（已执行）

> **状态：迁移已于 2026-08-15 完成。** pytest 21 例全绿（含 FakeLLM 图集成测试），
> CLI / 真实 LLM 端到端验证通过，历史工单数据已迁至 `var/tickets.db`。
> 下表保留作为迁移审计记录。

当前仓库为平铺结构，按下表迁移到目标结构（纯移动 + import 路径调整，无逻辑改动）：

| 现有文件（根目录） | 目标位置 |
|--------------------|----------|
| `config.py` | `src/servicebot/config.py` |
| `model_factory.py` | `src/servicebot/llm/factory.py` |
| `nodes.py` 中的 `structured_output` / `_extract_json` / `_schema_instruction` | `src/servicebot/llm/structured.py` |
| `nodes.py`（其余节点与路由） | `src/servicebot/agent/nodes.py` |
| `state.py` | `src/servicebot/agent/state.py` |
| `prompts.py` | `src/servicebot/agent/prompts.py` |
| `graph.py` | `src/servicebot/agent/graph.py` |
| `db.py` | `src/servicebot/ticketing/repository.py` |
| `kb_data.py` | `src/servicebot/knowledge/corpus.py` |
| `retriever.py` | `src/servicebot/knowledge/retriever.py` |
| `runtime.py` | `src/servicebot/runtime/session.py` |
| `cli.py` | `interfaces/cli.py` |
| `app.py` | `interfaces/app.py` |
| `evaluate.py` | `evaluation/evaluate.py` |
| `eval_cases.json` | `evaluation/cases.json` |
| `tickets.db` | `var/tickets.db`（改 `DB_PATH`，删除旧文件） |

迁移后统一改为包内绝对导入：

```python
# 迁移前（平铺）
from db import fill_ticket, lookup_order
from state import AgentState

# 迁移后（包内）
from servicebot.ticketing.repository import fill_ticket, lookup_order
from servicebot.agent.state import AgentState
```

并在根目录补一个可编辑安装（让 `evaluation/`、`tests/`、`interfaces/` 都能找到包）：

```
pyproject.toml   # [project] name="servicebot" + setuptools src-layout 配置
```

```bash
pip install -e .        # 一次性
python -m interfaces.cli          # 或在 pyproject 中注册 console_script: servicebot-cli
streamlit run interfaces/app.py
python -m evaluation.evaluate --limit 8
```

> 注意：`graph.py` 中 checkpointer 的序列化白名单需要同步更新为新的模块路径：
> `[("servicebot.agent.state", "IntentResult"), ("servicebot.agent.state", "Entities")]`

**执行时的补充决定**（与原蓝图的微小差异及理由）：

| 差异 | 理由 |
|------|------|
| 订单种子数据保留在 `ticketing/repository.py`，未移入 `knowledge/corpus.py` | 订单属工单领域数据；若放 knowledge 层会导致 ticketing 反向依赖 knowledge，违反第 5 节依赖规则 |
| `llm/factory.py` 增加 `init_llm()` / `current_llm()` 实例管理 | 结构化输出与节点共用同一 LLM 实例（热切换后同步生效），实例管理归口模型访问层 |
| 新增 `tests/conftest.py` | 用临时库隔离测试与开发数据（`DB_PATH` 指向 temp 目录） |
| `.env` / `.env.example` 的 `DB_PATH` 同步改为 `var/tickets.db` | 与新默认值一致 |

---

## 10. 配置说明

所有配置集中在 `.env`（模板见 `.env.example`）：

| 变量 | 默认 | 说明 |
|------|------|------|
| `LLM_PROVIDER` | `openai` | `openai`（兼容智谱/DeepSeek/OpenAI）或 `ollama` |
| `OPENAI_API_KEY` | — | API Key |
| `OPENAI_BASE_URL` | 智谱 | 兼容端点，可指向 DeepSeek/OpenAI |
| `OPENAI_MODEL` | `glm-4-flash` | 模型名 |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | 本地服务地址 |
| `OLLAMA_MODEL` | `qwen2.5:7b` | 本地模型名 |
| `DB_PATH` | `tickets.db`（目标：`var/tickets.db`） | 工单库路径 |
| `CONFIDENCE_THRESHOLD` | `0.6` | 低于该置信度即转人工 |
| `RAG_PROVIDER` | `auto` | 检索模式：auto（有向量库用语义检索，失败降级 TF-IDF）/ vector / tfidf |
| `EMBEDDING_PROVIDER` | 空（跟随 `LLM_PROVIDER`） | 嵌入提供方 `openai`/`ollama`；DeepSeek 无嵌入 API 需显式指定 |
| `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` | 空（回落 `OPENAI_*`） | 嵌入独立凭证：对话与嵌入可来自不同厂商（如 DeepSeek 对话 + 智谱嵌入） |
| `EMBEDDING_MODEL_OPENAI` | `embedding-3` | OpenAI 兼容嵌入模型名 |
| `EMBEDDING_MODEL_OLLAMA` | `nomic-embed-text` | 本地嵌入模型名（中文场景建议 `bge-m3`） |
| `VECTOR_DB_PATH` | `var/vector_db` | ChromaDB 持久化目录 |
| `CHECKPOINT_DB_PATH` | `var/checkpoints.db` | LangGraph 检查点库（HITL 中断状态持久化） |
| `LOG_DIR` / `LOG_LEVEL` | `var/logs` / `INFO` | 结构化 JSONL 日志目录与级别（控制台固定 WARNING） |
| `LANGSMITH_TRACING` 等 | 未设置 | LangSmith 追踪（`API_KEY` / `PROJECT` / `ENDPOINT`），设置即开启，未设即关闭 |

CLI 内可用 `/switch ollama|openai` 运行时热切换（`settings.provider` 赋值 + `graph.rebuild()`）。

---

## 11. 扩展路线

结构已为以下演进预留接缝：

| 方向 | 改动位置 | 说明 |
|------|----------|------|
| ~~语义检索升级~~ ✅ 已完成（2026-08-15） | `knowledge/vector_store.py` + `llm/embeddings.py` | ChromaDB + 嵌入（智谱 embedding-3 / Ollama bge-m3），`retrieve()` 签名未变；`RAG_PROVIDER=auto` 自动降级 TF-IDF |
| ~~持久化 checkpoint~~ | `agent/graph.py` | 已完成：`SqliteSaver` 落盘 var/checkpoints.db，重启后人工会话可恢复；多实例可再升 `PostgresSaver` |
| ~~可观测性~~ | `observability.py` | 已完成：本地 JSONL 结构化日志（LLM 调用/节点耗时/轮次边界）+ LangSmith 环境变量式追踪（metadata 含 thread_id/模型/入口） |
| 工单库换 Postgres | `ticketing/repository.py` | 单点替换，接口不变 |
| 多轮上下文 | `agent/state.py` + `nodes.py` | `messages` 字段已预留历史 |
| 新增意图（如退款专项） | `state.py` 契约 + `prompts.py` + 评测集 | 同步扩三类位置 |
| REST API 服务 | 新增 `interfaces/api.py` | 直接调用 `runtime/session.py` |
| 自动回归 | `tests/` | 路由规则与 JSON 解析均为纯函数，零成本覆盖 |

---

*文档版本：v1.2 · 2026-08-15 · v1.0 定义蓝图；v1.1 完成迁移并记录执行差异；v1.2 接入向量检索（ChromaDB + 双嵌入支持，含幂等入库与 auto 降级）*

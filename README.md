# ServiceBot —— 智能客服工单处理 Agent

基于 **LangGraph** 的智能客服工单处理 Agent。模拟企业客服场景：自动识别用户问题类型（**咨询 / 投诉 / 建议**）、提取关键信息（**订单号、问题描述**）、**RAG 检索知识库**辅助回复，复杂问题通过**原生 HITL 机制**实时转人工，支持工单状态**全流程管理**，并配有**评测体系**量化分类质量。

> 适合作为 LLM / Agent 方向的简历项目：覆盖 LangGraph 状态机、结构化输出、RAG、Human-in-the-loop、Agent 评测等核心知识点。

## ✨ 核心能力

| 能力 | 说明 |
|------|------|
| 🎯 意图分类 | LLM 结构化输出判定 咨询/投诉/建议，附带置信度与严重度 |
| 🔍 实体提取 | 自动抽取订单号、商品、问题描述、联系方式 |
| 📚 **RAG 知识库** | **ChromaDB 向量检索**（智谱 embedding-3 / 本地 Ollama bge-m3）检索 FAQ/政策；嵌入不可用时自动降级 TF-IDF，任何环境都有 RAG |
| 🗂️ 工单管理 | SQLite 存储，状态机：`open→in_progress→pending_human/auto_resolved→resolved→closed` |
| 🧑‍💻 **原生 HITL** | `interrupt` + `checkpointer` 暂停图、真人接管后 `Command(resume=...)` 恢复 |
| 📊 **评测体系** | 60 条标注样本（意图×严重度×规则边界×鲁棒性输入），跑出意图准确率/转人工 P/R/F1/抽取准确率 |
| 💻 **双界面** | CLI 多轮对话 + Streamlit Web UI（聊天 + 工单面板） |
| 🔌 模型可切换 | OpenAI 兼容 API（智谱/DeepSeek/OpenAI）⇄ 本地 Ollama 一键切换 |

## 🏗️ 架构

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

## 🔀 路由与转人工规则

工单在 `route` 节点按以下条件分流，**任一命中即转人工**（走 HITL）：

1. 模型判定 `needs_human=true`（涉及索赔/法律/数据安全/超出客服能力等）
2. **严重度 = high**
3. 意图分类置信度低于阈值（模型自己都不确定）

其中有**两条方向相反的硬性业务规则**（均为"提示词 + 代码层"双保险）：

> **规则 A：用户提出赔偿/索赔 → 严重度一律 high**

- **提示词层**：在意图分类 prompt 里写明该强制规则；
- **代码层**：`classify_intent` 节点对"赔偿/索赔/赔款/赔钱/经济补偿/补偿损失"等关键词做硬兜底，即便弱模型漏判也强制置 high。

severity 变 high 后，路由条件②自动命中 → 必然进入人工兜底，**高风险的赔偿诉求绝不会被自动回复**。

> **规则 B：纯寒暄（你好/在吗/hi…）→ 硬放行自动应答**

模型对"无实质内容"的输入天然给出低置信度（如"你好"只有 0.3），会被路由条件③误转人工。代码层在剔除标点/语气词后判定纯寒暄（长度 ≤6 且只含问候词），强制 `confidence≥0.95 / severity=low / needs_human=false`——问候语不该打扰真人客服。

"关键决策不全信模型、保留硬性拦截（高风险强制拦截转人工 + 低风险强制放行自助）"是本项目的核心设计思想之一；两条规则恰好互为镜像。

## 🚀 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt   # 依赖清单
pip install -e .                  # 以 src layout 安装核心包 servicebot
```

### 2. 配置模型
```bash
cp .env.example .env   # 然后编辑 .env
```
- **智谱 GLM / DeepSeek / OpenAI**：`LLM_PROVIDER=openai`，填 `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL`
- **本地 Ollama**：先 `ollama pull qwen2.5:7b`，设 `LLM_PROVIDER=ollama`

### 3. 运行
```bash
# CLI 模式
python -m interfaces.cli

# 或 Web UI 模式（浏览器自动打开）
streamlit run interfaces/app.py

# 跑测试（36 例，含 FakeLLM/FakeEmbeddings，零 API 费用、零网络）
pytest
```

### 4. 启用向量检索（可选，推荐）
```bash
# 方式 A：本地 Ollama（离线）：ollama pull bge-m3，然后 .env 设
#   EMBEDDING_PROVIDER=ollama  EMBEDDING_MODEL_OLLAMA=bge-m3
# 方式 B：智谱 embedding-3（.env 设，可与 DeepSeek 对话模型混用）
#   EMBEDDING_PROVIDER=openai  EMBEDDING_API_KEY=你的智谱key
#   EMBEDDING_BASE_URL=https://open.bigmodel.cn/api/paas/v4
python scripts/build_kb.py   # 幂等入库；之后 RAG_PROVIDER=auto 自动用语义检索
```
> 不跑这步也没关系：auto 模式自动用 TF-IDF，功能照常。

### 5. 跑评测（量化分类质量）
```bash
python -m evaluation.evaluate            # 全部 60 条
python -m evaluation.evaluate --limit 8  # 快速验证
```

## 🔭 可观测性（结构化日志 + LangSmith）

**本地结构化日志（默认开启，离线可用）**：每次运行自动把 JSON Lines 写入
`var/logs/servicebot.jsonl`（按 10MB 轮转），内容包括：
- 轮次边界（`turn_start` / `resume` / `turn_end`：thread_id、入口、单号、状态）；
- 每次 LLM 调用（`llm_start` / `llm_end`：模型、耗时、token 用量、输入输出摘要）；
- 图节点耗时（`chain_end`：节点名、latency_ms、输出键）；
- RAG 降级告警（`rag_fallback`）。控制台固定只出 WARNING，不污染界面。

`LOG_DIR` / `LOG_LEVEL` 可在 .env 调整。逐行都是合法 JSON，可直接
`jq -c 'select(.event=="llm_end")' var/logs/servicebot.jsonl` 分析耗时与 token。

**LangSmith 云端追踪（可选，零代码）**：在 .env 中取消注释并填入
`LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY`（项目名 `LANGSMITH_PROJECT`）即可，
langchain/langgraph 自动埋点——graph → 节点 → LLM 调用（含结构化输出的重试）
全嵌套展示；trace 自带 `thread_id` / 模型 / 入口（cli/streamlit）元数据可过滤。
评测脚本的调用同样会被追踪。实现见 `src/servicebot/observability.py`。

## 📊 实测评测结果（DeepSeek，60 条扩充集）

| 指标 | 结果 |
|------|------|
| 意图分类准确率 | **96.7%** |
| 严重度准确率 | 96.7% |
| 转人工 P / R / F1 | **0.95 / 0.95 / 0.95** |
| 订单号抽取准确率 | **100%**（含英文/emoji/错别字输入） |

> 初版 25 条"常规样例"曾拿到 100% / 96% / F1=1.00；扩充到 60 条后刻意加入了
> 规则边界与鲁棒性样例，指标回落是**预期行为**——集子变难了，才能继续暴露问题。
> 当前暴露的典型短板（面试可深讲）：
> ①「隐私/数据/超范围」类问题该转人工但模型摇摆（规则 2/3 触发依赖提示词理解）；
> ②无赔偿关键词的资金/安全类升级（重复扣款、假货指控）严重度易判低一档
> ——但**转人工兜底仍然正确触发**，高风险未被漏接；
> ③「抱怨式建议」（登录太烂赶紧优化）在 suggestion/complaint 边界摇摆，属可商榷标注。

## 💬 演示话术

| 类型 | 示例 | 预期 |
|------|------|------|
| 寒暄 | `你好` | 硬放行自动应答（模型低置信度也不再误转人工） |
| 咨询 | `我的订单 ORD-1001 还没到，想问下物流进度` | 自动回复（带订单+物流信息） |
| 咨询(RAG) | `发票怎么开具，需要多久` | 自动回复（引用知识库：电子普票/专票时效） |
| 投诉 | `我买的蓝牙耳机外壳有划痕` | 自动回复致歉+登记 |
| 赔偿(强制high) | `耳机有杂音，要求赔偿` | 严重度强制 high → **触发 HITL** |
| **转人工** | `你们系统把我三年数据全弄丢了！！必须赔偿！！！` | **触发 HITL**，由你以客服身份接管回复 |
| 建议 | `建议增加夜间客服时段` | 致谢+登记 |

CLI 斜杠命令：`/list` `/ticket <单号>` `/close <单号>` `/switch ollama|openai` `/reset` `/quit`

## 🧠 关键技术点（面试可深讲）

1. **结构化输出的工程权衡**：`with_structured_output()` 的 `json_schema`/`function_calling`/`json_mode` 在 thinking 模型上分别被拒，最终改用「prompt 注入 schema + 手动解析 JSON + pydantic 校验 + 重试」的鲁棒方案，兼容所有模型。
2. **原生 HITL**：用 `interrupt()` 暂停、`SqliteSaver` 持久化检查点（var/checkpoints.db）、`Command(resume=...)` 恢复；并解决「resume 时节点重跑导致状态机重复写入」的幂等问题。
3. **RAG 两级演进 + 可用性设计**：先以 jieba+TF-IDF 落地零依赖基线，再接入 ChromaDB 向量检索（智谱 embedding-3 / 本地 bge-m3），全程 `retrieve()` 契约不变、调用方零改动。三个工程细节可深讲：①幂等入库（语料+嵌入模型指纹共同 hash，重跑不重嵌入、换模型自动作废旧向量）；②`RAG_PROVIDER=auto` 自动降级（嵌入 API 挂了 → 会话级回 TF-IDF，RAG 永不不可用）；③实测语义检索对**词面无重叠的改写**召回显著优于 TF-IDF（如「买的东西啥时候能送到手里」TF-IDF 零命中、向量检索命中发货时效）；还踩过 nomic-embed-text 对中文区分度差、langchain 默认 tiktoken 分块导致兼容端点 404 等真实坑。
4. **Agent 评测**：构建标注集，量化意图/实体/路由质量，用 F1 衡量转人工决策（最关键的安全指标）。
5. **关键决策的硬性兜底（成对）**：高风险规则（"要求赔偿→必转人工"）与低风险规则（"纯寒暄→必自助"，规避模型对空内容输入的低置信度误判）均采用"提示词 + 关键词硬拦截"双保险；`route` 再用 severity/confidence 做二次兜底。另一个隐蔽 bug 的教训：`finalize` 曾按 `needs_human` 标志（而非实际支路）流转状态，导致"低置信度转人工但 needs_human=false"时非法流转崩溃——修复为 `human_handoff` 写入 `handled_by` 实际路径标记，状态机以事实为准。

## 📁 项目结构

```
ServiceBot/
├── pyproject.toml              # 打包配置（src layout，pip install -e .）
├── src/servicebot/             # 核心包
│   ├── config.py               #   配置加载（.env）
│   ├── llm/                    #   模型访问层（provider 切换 + 结构化输出 + 嵌入工厂）
│   │   ├── factory.py          #     OpenAI 兼容 / Ollama LLM 实例管理
│   │   ├── embeddings.py       #     嵌入模型工厂（智谱 embedding-3 / Ollama bge-m3）
│   │   └── structured.py       #     手动 JSON 结构化输出（解析+校验+重试）
│   ├── agent/                  #   LangGraph 编排
│   │   ├── state.py            #     AgentState + Pydantic 契约
│   │   ├── prompts.py          #     各节点 prompt 模板
│   │   ├── nodes.py            #     节点（分类/提取/建单/路由/回复(RAG)/人工(interrupt)/收尾）
│   │   └── graph.py            #     StateGraph 组装 + 条件边 + checkpointer
│   ├── ticketing/repository.py #   SQLite 工单库（建表/种子/CRUD/状态机）
│   ├── knowledge/              #   RAG 知识层（corpus 语料 + retriever 调度器 + vector_store 向量检索）
│   └── runtime/session.py      #   对话运行时（封装 interrupt/resume 两段式）
├── interfaces/                 # 入口层
│   ├── cli.py                  #   CLI（python -m interfaces.cli）
│   └── app.py                  #   Streamlit Web UI
├── evaluation/                 # 评测（横切，只依赖核心包公开接口）
│   ├── evaluate.py             #   python -m evaluation.evaluate
│   └── cases.json              #   60 条标注样本（边界/鲁棒性覆盖）
├── tests/                      # pytest 测试（含 FakeLLM 图集成 + FakeEmbeddings 向量检索）
├── scripts/                    # reset_db.py 重建工单库 · build_kb.py 知识库向量入库
└── var/                        # 运行时产物（tickets.db + vector_db/，自动生成）
```

> 详细的分层职责、依赖规则与数据流见 [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)。

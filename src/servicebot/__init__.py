"""ServiceBot —— 智能客服工单处理 Agent 核心包。

分层：
    llm/        模型访问层（provider 切换、结构化输出）
    agent/      LangGraph 编排（状态、节点、提示词、图）
    ticketing/  工单领域层（SQLite 存储与状态机）
    knowledge/  RAG 知识层（语料 + TF-IDF 检索）
    runtime/    会话运行时（HITL 两段式封装）
"""

__version__ = "0.1.0"

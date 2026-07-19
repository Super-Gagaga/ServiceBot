"""LangGraph 节点函数 —— 每个节点读/写 AgentState 的一部分。

节点流水线：
  classify_intent → extract_entities → create_ticket → [route 条件边]
                                                   ├→ generate_reply (auto)
                                                   └→ human_handoff
  两条支路最终都汇入 finalize。

结构化输出的通用实现（JSON 解析 + 校验 + 重试）在 llm/structured.py；
本模块只保留业务节点逻辑。
"""
from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from servicebot.agent.prompts import (
    ENTITY_EXTRACT_PROMPT,
    INTENT_CLASSIFY_PROMPT,
    REPLY_GENERATE_PROMPT,
    intent_cn,
    reply_style,
)
from servicebot.agent.state import AgentState, Entities, IntentResult
from servicebot.config import settings
from servicebot.llm.factory import current_llm
from servicebot.llm.structured import structured_output
from servicebot.ticketing.repository import (
    fill_ticket,
    lookup_order,
    next_ticket_no,
    update_status,
)


# --------------------------------------------------------------------------- #
# 1. 意图分类
# --------------------------------------------------------------------------- #
# 赔偿类关键词：命中即强制 high。作为提示词规则的"硬兜底"，
# 避免弱模型漏判这条高风险规则（即便提示词要求，模型偶尔也会忽略）。
_COMPENSATION_KEYWORDS = ("赔偿", "索赔", "赔款", "赔钱", "经济补偿", "补偿损失")

# 寒暄/问候词：纯问候语机器人完全可自动应答。模型对这类"无实质内容"的输入
# 常给出很低的置信度（如 0.3），会被路由条件③误判转人工——实际毫无必要。
_GREETING_TOKENS = (
    "你好", "您好", "在吗", "在么", "早上好", "中午好", "下午好", "晚上好",
    "哈喽", "嗨", "hello", "hi",
)
# 问候语常带的标点与语气助词，判定前先剔除
_GREETING_PUNCT = re.compile(r"[\s，。、！？?!,.;:：；~～]+")
_GREETING_PARTICLES = re.compile(r"[啊呀哦嗯了呢吧]")


def _is_trivial_greeting(text: str) -> bool:
    """是否为纯寒暄（去掉标点/语气词后很短且只含问候词）。

    例："你好" "您好！" "在吗？" "hi~" "你好呀" → True
        "你好，发票怎么开" "在吗 ORD-1001 催发货" → False（有实质内容，靠长度截断）
    """
    stripped = _GREETING_PARTICLES.sub("", _GREETING_PUNCT.sub("", text)).lower()
    return 0 < len(stripped) <= 6 and any(t in stripped for t in _GREETING_TOKENS)


def classify_intent(state: AgentState) -> dict:
    """判定意图/置信度/严重度/是否转人工。

    含两道硬性兜底（路由关键决策不完全依赖模型，方向相反的一对）：
    - 赔偿/索赔关键词 → 强制 severity=high（高风险绝不漏接）；
    - 纯寒暄 → 强制 confidence≥0.95 / severity=low / needs_human=false
      （低风险不该打扰真人，规避模型对空内容输入的天然低置信度）。
    """
    result = structured_output(IntentResult, INTENT_CLASSIFY_PROMPT, state["user_input"])

    # 硬兜底 1：命中赔偿关键词 → 强制 high（不依赖模型是否遵守提示词）
    if any(k in state["user_input"] for k in _COMPENSATION_KEYWORDS):
        if result.severity != "high":
            result = result.model_copy(update={"severity": "high"})

    # 硬兜底 2：纯寒暄 → 硬放行自动应答（与兜底 1 对称）
    if _is_trivial_greeting(state["user_input"]):
        result = result.model_copy(update={
            "confidence": max(result.confidence, 0.95),
            "severity": "low",
            "needs_human": False,
        })

    return {"intent": result, "needs_human": result.needs_human}


# --------------------------------------------------------------------------- #
# 2. 实体提取
# --------------------------------------------------------------------------- #
def extract_entities(state: AgentState) -> dict:
    """抽取订单号、商品、问题描述、联系方式。"""
    entities = structured_output(Entities, ENTITY_EXTRACT_PROMPT, state["user_input"])
    return {"entities": entities}


# --------------------------------------------------------------------------- #
# 3. 建单 / 回填
# --------------------------------------------------------------------------- #
def create_ticket(state: AgentState) -> dict:
    """生成单号、回填意图与实体、置为 in_progress，并尝试查订单上下文。"""
    ticket_no = next_ticket_no()
    intent = state["intent"]
    entities = state["entities"]

    fill_ticket(
        ticket_no,
        user_input=state["user_input"],
        intent=intent.intent,
        severity=intent.severity,
        order_id=entities.order_id,
        product=entities.product,
        description=entities.description,
        contact=entities.contact,
        status="in_progress",
    )

    order_ctx = None
    if entities.order_id:
        order_ctx = lookup_order(entities.order_id)

    return {
        "ticket_no": ticket_no,
        "order_ctx": order_ctx,
        "status": "in_progress",
    }


# --------------------------------------------------------------------------- #
# 4. 路由（条件边）
# --------------------------------------------------------------------------- #
def route(state: AgentState) -> str:
    """决定走自动回复还是人工兜底。

    转人工条件（任一）：
      - 模型判定 needs_human=True
      - 严重度 high
      - 置信度低于阈值（模型自己都不确定）
    """
    intent = state["intent"]
    if state.get("needs_human"):
        return "human"
    if intent.severity == "high":
        return "human"
    if intent.confidence < settings.confidence_threshold:
        return "human"
    return "auto"


# --------------------------------------------------------------------------- #
# 5a. 自动回复（含 RAG：先检索知识库，再据此生成回复）
# --------------------------------------------------------------------------- #
def generate_reply(state: AgentState) -> dict:
    """按意图生成标准化回复，附带订单上下文与检索到的知识库条目。"""
    # 延迟导入：jieba/numpy 较重，且首条消息未必走本节点
    from servicebot.knowledge import retriever as retriever_mod

    intent = state["intent"]

    # RAG：检索与用户问题最相关的知识库条目（top-2）
    kb_hits = retriever_mod.retrieve(state["user_input"], k=2)
    kb_block = ""
    if kb_hits:
        kb_lines = [f"【{h['title']}】{h['content']}" for h in kb_hits]
        kb_block = "\n\n知识库参考：\n" + "\n".join(kb_lines)

    # 把已知信息拼成给模型的用户消息，使其回复更具体
    ctx_lines = [f"用户消息：{state['user_input']}"]
    if state.get("order_ctx"):
        o = state["order_ctx"]
        ctx_lines.append(
            f"订单信息：{o['order_id']}（{o['product']}），"
            f"状态：{o['status']}，物流：{o['logistics']}"
        )
    if state["entities"].description:
        ctx_lines.append(f"问题摘要：{state['entities'].description}")

    system_prompt = REPLY_GENERATE_PROMPT.format(
        intent_cn=intent_cn(intent.intent),
        style=reply_style(intent.intent),
    ) + kb_block

    reply = current_llm().invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content="\n".join(ctx_lines)),
    ]).content

    return {"reply": reply.strip(), "kb_context": kb_hits}


# --------------------------------------------------------------------------- #
# 5b. 人工兜底（原生 HITL：interrupt + checkpointer）
# --------------------------------------------------------------------------- #
def human_handoff(state: AgentState) -> dict:
    """把工单标记为 pending_human，通过 interrupt() 暂停图，等待真人客服回复。

    这是 LangGraph 原生的人工接管机制：
      - interrupt(payload) 会暂停整个图的执行，把 payload 交给调用方；
      - 调用方（CLI / Streamlit）拿到 payload 后展示给真人客服，收集回复；
      - 用 Command(resume=回复内容) 恢复执行，此时 interrupt() 的返回值即真人回复。

    节点本身不做任何界面输出（与展示层解耦），UI 由 runtime/cli/app 负责。
    """
    intent = state["intent"]
    entities = state["entities"]
    ticket_no = state["ticket_no"]
    order_ctx = state.get("order_ctx") or {}

    # 先置为 pending_human（in_progress → pending_human）
    update_status(ticket_no, "pending_human")

    # 构造交给真人客服的工单上下文
    payload = {
        "ticket_no": ticket_no,
        "intent": intent_cn(intent.intent),
        "severity": intent.severity,
        "confidence": round(intent.confidence, 2),
        "reason": intent.reason,
        "user_input": state["user_input"],
        "order_id": entities.order_id,
        "product": order_ctx.get("product"),
        "order_status": order_ctx.get("status"),
        "description": entities.description,
    }

    # 暂停图；恢复时返回值即为真人客服的回复文本
    human_reply = interrupt(payload)
    if not isinstance(human_reply, str) or not human_reply.strip():
        human_reply = "您好，您的问题已收到，专属客服将在 1 小时内与您联系，请保持电话畅通。"
    # handled_by 标记实际走了人工支路：finalize 依据它（而非 needs_human 标志）
    # 决定状态流转——needs_human=false 也可能因低置信度/高严重度被 route 送来人工
    return {"reply": human_reply.strip(), "handled_by": "human"}


# --------------------------------------------------------------------------- #
# 6. 收尾：落库最终状态
# --------------------------------------------------------------------------- #
def finalize(state: AgentState) -> dict:
    """根据实际走的支路，把工单推进到 auto_resolved / resolved。

    以 handled_by=="human"（human_handoff 写入的实际路径标记）为准判断，
    needs_human 标志仅作兜底：route 可能因「低置信度 / severity=high」在
    needs_human=false 时也走人工支路，此时工单停在 pending_human，
    只允许流转到 resolved（曾因按 needs_human 分支导致非法流转崩溃）。
    """
    ticket_no = state["ticket_no"]
    reply = state.get("reply", "")
    if state.get("handled_by") == "human" or state.get("needs_human"):
        # 人工已回复：pending_human → resolved
        update_status(ticket_no, "resolved", resolution=reply)
        status = "resolved"
    else:
        # 自动回复：in_progress → auto_resolved
        update_status(ticket_no, "auto_resolved", resolution=reply)
        status = "auto_resolved"
    return {"status": status}

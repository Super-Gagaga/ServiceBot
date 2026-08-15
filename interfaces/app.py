"""ServiceBot Web UI —— Streamlit 聊天界面 + 工单面板 + HITL 接管。

运行（仓库根目录）： streamlit run interfaces/app.py
"""
from __future__ import annotations

import streamlit as st

from servicebot.agent.prompts import intent_cn
from servicebot.config import current_model_name, current_provider_name
from servicebot.runtime import session
from servicebot.ticketing import repository

st.set_page_config(page_title="ServiceBot 智能客服", page_icon="🎧", layout="wide")

STATUS_BADGE = {
    "open": "🆕 待处理", "in_progress": "⏳ 处理中",
    "pending_human": "🚨 待人工", "auto_resolved": "🤖 已自动处理",
    "resolved": "✅ 已解决", "closed": "📁 已关闭",
}


# ----------------------- 会话状态初始化 ----------------------- #
if "messages" not in st.session_state:
    st.session_state.messages = []
if "handoff" not in st.session_state:  # {"thread_id":..., "payload":...} 或 None
    st.session_state.handoff = None


# ----------------------- 辅助：从 state 构造详情 ----------------------- #
def _details_from_state(state: dict) -> dict:
    intent = state.get("intent")
    entities = state.get("entities")
    kb = state.get("kb_context") or []
    return {
        "ticket_no": state.get("ticket_no"),
        "status": state.get("status"),
        "intent": intent_cn(intent.intent) if intent else "-",
        "severity": intent.severity if intent else "-",
        "confidence": round(intent.confidence, 2) if intent else None,
        "needs_human": intent.needs_human if intent else False,
        "order_id": entities.order_id if entities else None,
        "kb": [(h["title"], h["score"]) for h in kb],
    }


def _render_details(d: dict):
    """在 bot 消息下用 expander 展示处理过程。"""
    with st.expander("🔎 处理详情"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("单号", d["ticket_no"])
        c2.metric("意图", d["intent"])
        c3.metric("严重度", d["severity"])
        c4.metric("状态", STATUS_BADGE.get(d["status"], d["status"]))
        st.caption(
            f"置信度 {d['confidence']}　|　需人工：{'是' if d['needs_human'] else '否'}"
            f"　|　订单：{d['order_id'] or '无'}"
        )
        if d["kb"]:
            st.caption("📚 知识库命中：" + "、".join(f"{t}({s:.2f})" for t, s in d["kb"]))


# ----------------------- 渲染历史 ----------------------- #
st.title("🎧 ServiceBot 智能客服工单 Agent")
st.caption(
    f"LangGraph · 意图分类/实体提取/RAG/原生HITL　|　当前模型："
    f"{current_provider_name()} → {current_model_name()}"
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("details"):
            _render_details(msg["details"])


# ----------------------- 侧边栏：工单面板 ----------------------- #
with st.sidebar:
    st.header("🗂️ 工单面板")
    tickets = repository.list_tickets()
    if not tickets:
        st.info("暂无工单。发条消息试试吧！")
    else:
        st.caption(f"共 {len(tickets)} 张")
        for t in tickets[:30]:
            status = STATUS_BADGE.get(t["status"], t["status"])
            st.markdown(
                f"**{t['ticket_no']}**　{status}　"
                f"{intent_cn(t.get('intent') or '-')}"
            )
            st.caption((t.get("user_input") or "")[:28])
    st.divider()
    st.caption(
        "演示话术：\n"
        "• 咨询：`我的订单 ORD-1001 物流`\n"
        "• 转人工：`数据全丢了！必须赔偿！！`\n"
        "• 建议：`建议增加夜间客服`"
    )


# ----------------------- 输入处理 ----------------------- #
placeholder = (
    "✍️ 请以客服身份输入回复…" if st.session_state.handoff else "输入您的问题…"
)
prompt = st.chat_input(placeholder)

if prompt:
    # 用户消息入历史
    st.session_state.messages.append({"role": "user", "content": prompt})

    if st.session_state.handoff:
        # 当前处于人工接管：这条输入即为真人客服的回复 → resume
        ho = st.session_state.handoff
        try:
            res = session.resume(ho["thread_id"], prompt, source="streamlit")
            state = res["state"]
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"🧑‍💻 **人工客服已回复：**\n\n{state.get('reply', '')}",
                    "details": _details_from_state(state),
                }
            )
            st.session_state.handoff = None
        except Exception as e:
            st.session_state.messages.append(
                {"role": "assistant", "content": f"❌ 恢复失败：{e}"}
            )
    else:
        # 正常一轮对话
        try:
            res = session.start_turn(prompt, source="streamlit")
            if res["handoff"]:
                # 命中人工节点：图已暂停，等待真人回复
                payload = res["handoff"]
                st.session_state.handoff = {
                    "thread_id": res["thread_id"],
                    "payload": payload,
                }
                p = payload
                content = (
                    "🚨 **该问题已转人工处理，请您（客服）接管回复。**\n\n"
                    f"- 单号：{p.get('ticket_no')}\n"
                    f"- 意图：{p.get('intent')}　严重度：{p.get('severity')}"
                    f"　置信度：{p.get('confidence')}\n"
                    f"- 判定理由：{p.get('reason')}\n"
                    f"- 用户原话：{p.get('user_input')}\n"
                    f"- 订单：{p.get('order_id') or '无'}\n\n"
                    "👉 请在下方输入框以客服身份回复，发送即完成接管。"
                )
                st.session_state.messages.append(
                    {"role": "assistant", "content": content, "details": None}
                )
            else:
                state = res["state"]
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": state.get("reply", "（无回复）"),
                        "details": _details_from_state(state),
                    }
                )
        except Exception as e:
            st.session_state.messages.append(
                {"role": "assistant", "content": f"❌ 处理失败：{e}"}
            )

    st.rerun()

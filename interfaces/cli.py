"""ServiceBot CLI 入口 —— 多轮对话 + 人工接管 + 斜杠命令。

运行（仓库根目录）： python -m interfaces.cli
"""
from __future__ import annotations

import sys

from servicebot.agent import graph as graph_mod  # noqa: F401  （/switch 时调用 graph_mod.rebuild）
from servicebot.agent.prompts import intent_cn
from servicebot.config import current_model_name, current_provider_name, settings
from servicebot.runtime import session
from servicebot.ticketing import repository

# --------------------------------------------------------------------------- #
# 状态流转、意图的中文映射（用于展示）
# --------------------------------------------------------------------------- #
STATUS_BADGE = {
    "open": "🆕 待处理",
    "in_progress": "⏳ 处理中",
    "pending_human": "🚨 待人工",
    "auto_resolved": "🤖 已自动处理",
    "resolved": "✅ 已解决",
    "closed": "📁 已关闭",
}


def status_badge(s: str) -> str:
    return STATUS_BADGE.get(s, s)


# --------------------------------------------------------------------------- #
# 展示
# --------------------------------------------------------------------------- #
BANNER = r"""
   _____                 _           ____        __
  / ___/___  ______   __(_)_______  / __ )____  / /_
  \__ \/ _ \/ ___/ | / / / ___/ _ \/ __  / __ \/ __/
 ___/ /  __/ /   | |/ / / /__/  __/ /_/ / /_/ / /_
/____/\___/_/    |___/_/\___/\___/_____/\____/\__/

  智能客服工单处理 Agent · LangGraph
"""


def print_banner() -> None:
    print(BANNER)
    print(f"  当前模型：{current_provider_name()} → {current_model_name()}")
    print("  输入消息开始对话，输入 /help 查看命令，/quit 退出。\n")


def print_help() -> None:
    print(
        "\n命令：\n"
        "  /list                列出所有工单及状态\n"
        "  /ticket <单号>       查看指定工单详情\n"
        "  /close <单号>        关闭工单\n"
        "  /switch ollama|openai   切换模型提供方\n"
        "  /model               查看当前模型\n"
        "  /reset               开启新会话\n"
        "  /help                显示帮助\n"
        "  /quit                退出\n"
    )


def print_ticket_detail(t: dict) -> None:
    print("\n" + "-" * 56)
    print(f"单号：{t['ticket_no']}        状态：{status_badge(t['status'])}")
    print(f"意图：{intent_cn(t.get('intent') or '-')}    "
          f"严重度：{t.get('severity') or '-'}")
    if t.get("order_id"):
        print(f"订单：{t['order_id']}  商品：{t.get('product') or '-'}")
    print(f"用户原话：{t.get('user_input') or '-'}")
    if t.get("description"):
        print(f"问题摘要：{t['description']}")
    if t.get("resolution"):
        print(f"处理结果：{t['resolution']}")
    print(f"创建：{t.get('created_at')}    更新：{t.get('updated_at')}")
    print("-" * 56)


# --------------------------------------------------------------------------- #
# 斜杠命令
# --------------------------------------------------------------------------- #
def handle_command(line: str) -> bool:
    """处理斜杠命令。返回 True 表示已处理（本轮不再走 Agent）。"""
    parts = line.split()
    cmd = parts[0].lower()

    if cmd == "/help":
        print_help()

    elif cmd == "/list":
        tickets = repository.list_tickets()
        if not tickets:
            print("（暂无工单）")
        else:
            print(f"\n共 {len(tickets)} 张工单：")
            print("-" * 56)
            for t in tickets:
                print(f"{t['ticket_no']}  {status_badge(t['status']):<12}  "
                      f"{intent_cn(t.get('intent') or '-')}  "
                      f"{(t.get('user_input') or '')[:24]}")
            print("-" * 56)

    elif cmd == "/ticket":
        if len(parts) < 2:
            print("用法：/ticket <单号>")
        else:
            t = repository.get_ticket(parts[1])
            if t:
                print_ticket_detail(t)
            else:
                print(f"未找到工单：{parts[1]}")

    elif cmd == "/close":
        if len(parts) < 2:
            print("用法：/close <单号>")
        else:
            try:
                repository.update_status(parts[1], "closed")
                print(f"已关闭工单 {parts[1]}")
            except ValueError as e:
                print(f"❌ {e}")

    elif cmd == "/switch":
        if len(parts) < 2 or parts[1].lower() not in ("ollama", "openai"):
            print("用法：/switch ollama|openai")
        else:
            new_provider = parts[1].lower()
            settings.provider = new_provider
            # 重建图，让节点用新模型
            graph_mod.rebuild()
            print(f"✅ 已切换到 {current_provider_name()} → {current_model_name()}")

    elif cmd == "/model":
        print(f"当前模型：{current_provider_name()} → {current_model_name()}")

    elif cmd == "/reset":
        print("🧹 已开启新会话。")

    elif cmd in ("/quit", "/exit"):
        print("再见！👋")
        sys.exit(0)

    else:
        print(f"未知命令：{cmd}（/help 查看帮助）")

    return True


# --------------------------------------------------------------------------- #
# 单轮对话：跑图并展示
# --------------------------------------------------------------------------- #
def _handoff_prompt(payload: dict) -> str:
    """CLI 人工接管回调：把工单上下文展示给真人客服，读取其回复。"""
    print("\n" + "=" * 60)
    print("🚨  转人工处理（需人工接管）")
    print("=" * 60)
    print(f"单号：{payload.get('ticket_no')}")
    print(f"意图：{payload.get('intent')}  严重度：{payload.get('severity')}  "
          f"置信度：{payload.get('confidence')}")
    print(f"判定理由：{payload.get('reason')}")
    print(f"用户原话：{payload.get('user_input')}")
    if payload.get("order_id"):
        print(f"订单：{payload['order_id']} ({payload.get('product') or '未知'}) "
              f"状态：{payload.get('order_status') or '未知'}")
    if payload.get("description"):
        print(f"问题摘要：{payload['description']}")
    print("-" * 60)
    reply = input("✍️  客服回复> ").strip()
    if not reply:
        reply = "您好，您的问题已收到，专属客服将在 1 小时内与您联系，请保持电话畅通。"
    print("=" * 60 + "\n")
    return reply


def run_turn(user_input: str) -> None:
    """把用户输入送进 LangGraph，展示决策过程与回复。

    通过 session.run_turn_sync 处理：命中人工节点时，图会 interrupt 暂停，
    回调 _handoff_prompt 收集真人回复后 resume。
    """
    try:
        result = session.run_turn_sync(user_input, on_handoff=_handoff_prompt, source="cli")
    except Exception as e:
        print(f"\n❌ 处理失败：{e}")
        print("（请检查模型配置：API Key / base_url / Ollama 是否在运行）\n")
        return

    intent = result.get("intent")
    entities = result.get("entities")

    # —— 展示 Agent 决策过程（学习/演示用）——
    print("\n" + "=" * 56)
    print("🔎 处理过程")
    print("=" * 56)
    if intent:
        print(f"意图：{intent_cn(intent.intent)}  "
              f"严重度：{intent.severity}  "
              f"置信度：{intent.confidence:.2f}  "
              f"需人工：{'是' if intent.needs_human else '否'}")
        print(f"依据：{intent.reason}")
    if entities:
        ents = []
        if entities.order_id:
            ents.append(f"订单号={entities.order_id}")
        if entities.product:
            ents.append(f"商品={entities.product}")
        if entities.description:
            ents.append(f"问题={entities.description}")
        if entities.contact:
            ents.append(f"联系方式={entities.contact}")
        print("实体：" + ("  ".join(ents) if ents else "（无）"))
    kb = result.get("kb_context") or []
    if kb:
        print("📚 知识库命中：" + "、".join(f"{h['title']}({h['score']:.2f})" for h in kb))
    print(f"单号：{result.get('ticket_no')}  "
          f"状态：{status_badge(result.get('status', ''))}")
    print("-" * 56)
    print("💬 客服回复：")
    print(result.get("reply", "（无回复）"))
    print("=" * 56 + "\n")


# --------------------------------------------------------------------------- #
# 主循环
# --------------------------------------------------------------------------- #
def main() -> None:
    print_banner()

    while True:
        try:
            line = input("🙋 您> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！👋")
            break

        if not line:
            continue

        if line.startswith("/"):
            handle_command(line)
            continue

        run_turn(line)


if __name__ == "__main__":
    main()

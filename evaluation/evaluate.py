"""评测脚本 —— 衡量意图分类 / 实体提取的质量。

用法（仓库根目录）：
  python -m evaluation.evaluate              # 跑全部 60 条
  python -m evaluation.evaluate --limit 10   # 只跑前 10 条（快速验证）
  python -m evaluation.evaluate --show-all   # 打印每条详情

指标：
  - 意图分类：accuracy + 混淆矩阵
  - 严重度：accuracy
  - 需转人工(needs_human)：precision / recall / F1
  - 订单号抽取(order_id)：精确匹配 accuracy

样例集（cases.json，60 条）覆盖维度：
  - 三类意图 × 三级严重度的主流组合
  - 规则边界：赔偿关键词硬规则、隐私/数据安全、退款纠纷（medium 也须转人工）、
    超出客服范围、用户点名转人工
  - 鲁棒性：英文、错别字、emoji、寒暄、售前泛咨询
  - 实体抽取：订单号在句首/句中/句尾、无订单号

注意：每条样本会调用 2 次 LLM（意图+实体），60 条约 120 次调用，会产生少量 API 费用。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

from servicebot.agent.prompts import ENTITY_EXTRACT_PROMPT, INTENT_CLASSIFY_PROMPT
from servicebot.agent.state import Entities, IntentResult
from servicebot.llm.factory import init_llm
from servicebot.llm.structured import structured_output

EVAL_FILE = os.path.join(os.path.dirname(__file__), "cases.json")
INTENTS = ["consultation", "complaint", "suggestion"]


def load_cases():
    with open(EVAL_FILE, encoding="utf-8") as f:
        return json.load(f)


def predict(text: str):
    """返回 (IntentResult, Entities) 预测，失败返回 (None, None)。"""
    try:
        intent = structured_output(IntentResult, INTENT_CLASSIFY_PROMPT, text)
    except Exception as e:
        print(f"  ⚠️ 意图分类失败: {str(e)[:80]}", file=sys.stderr)
        intent = None
    try:
        entities = structured_output(Entities, ENTITY_EXTRACT_PROMPT, text)
    except Exception as e:
        print(f"  ⚠️ 实体提取失败: {str(e)[:80]}", file=sys.stderr)
        entities = None
    return intent, entities


# ----------------------- 指标计算 ----------------------- #
def accuracy(preds, labels):
    n = len(labels)
    if n == 0:
        return 0.0
    correct = sum(1 for p, g in zip(preds, labels) if p == g)
    return correct / n


def binary_f1(preds, labels, positive=True):
    tp = sum(1 for p, g in zip(preds, labels) if p == positive and g == positive)
    fp = sum(1 for p, g in zip(preds, labels) if p == positive and g != positive)
    fn = sum(1 for p, g in zip(preds, labels) if p != positive and g == positive)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1, tp, fp, fn


def confusion_matrix(preds, labels, labels_set):
    mat = defaultdict(lambda: defaultdict(int))
    for p, g in zip(preds, labels):
        mat[g][p] += 1
    return mat


def main():
    parser = argparse.ArgumentParser(description="客服 Agent 意图/实体评测")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    parser.add_argument("--show-all", action="store_true", help="打印每条详情")
    args = parser.parse_args()

    init_llm()
    cases = load_cases()
    if args.limit:
        cases = cases[: args.limit]

    print(f"载入 {len(cases)} 条样本，开始评测（每条 2 次 LLM 调用）...\n")

    rec = []  # 每条记录
    for i, c in enumerate(cases, 1):
        text = c["input"]
        intent, entities = predict(text)
        pi = intent.intent if intent else None
        ps = intent.severity if intent else None
        ph = intent.needs_human if intent else False
        po = entities.order_id if entities else None

        rec.append({
            "text": text,
            "intent_pred": pi, "intent_gold": c["intent"],
            "sev_pred": ps, "sev_gold": c["severity"],
            "human_pred": ph, "human_gold": c["needs_human"],
            "oid_pred": po, "oid_gold": c.get("order_id"),
            "ok": pi == c["intent"] and ps == c["severity"]
                  and ph == c["needs_human"] and po == c.get("order_id"),
        })
        flag = "✅" if rec[-1]["ok"] else "❌"
        print(f"[{i:>2}/{len(cases)}] {flag} {text[:30]}")
        if args.show_all or not rec[-1]["ok"]:
            print(f"        意图 pred={pi} gold={c['intent']} | "
                  f"严重度 pred={ps} gold={c['severity']} | "
                  f"人工 pred={ph} gold={c['needs_human']} | "
                  f"订单 pred={po} gold={c.get('order_id')}")

    # ----------------------- 汇总 ----------------------- #
    intent_acc = accuracy([r["intent_pred"] for r in rec], [r["intent_gold"] for r in rec])
    sev_acc = accuracy([r["sev_pred"] for r in rec], [r["sev_gold"] for r in rec])
    prec, rec_f1, f1, tp, fp, fn = binary_f1(
        [r["human_pred"] for r in rec], [r["human_gold"] for r in rec]
    )
    oid_acc = accuracy([r["oid_pred"] for r in rec], [r["oid_gold"] for r in rec])

    cm = confusion_matrix(
        [r["intent_pred"] for r in rec], [r["intent_gold"] for r in rec], INTENTS
    )

    n_ok = sum(1 for r in rec if r["ok"])
    print("\n" + "=" * 50)
    print("📊 评测报告")
    print("=" * 50)
    print(f"样本数：{len(rec)}    全字段正确：{n_ok}/{len(rec)} ({n_ok/len(rec):.0%})")
    print(f"意图分类准确率：   {intent_acc:.1%}")
    print(f"严重度准确率：     {sev_acc:.1%}")
    print(f"转人工 P/R/F1：    {prec:.2f} / {rec_f1:.2f} / {f1:.2f}   (TP={tp} FP={fp} FN={fn})")
    print(f"订单号抽取准确率： {oid_acc:.1%}")

    print("\n意图混淆矩阵（行=真实，列=预测）：")
    short = {"consultation": "咨询", "complaint": "投诉", "suggestion": "建议"}
    print(f"  {'':<6}" + "".join(f"{short[l]:<8}" for l in INTENTS))
    for g in INTENTS:
        print(f"  {short[g]:<6}" + "".join(f"{cm[g][p]:<8}" for p in INTENTS))
    print("=" * 50)


if __name__ == "__main__":
    main()

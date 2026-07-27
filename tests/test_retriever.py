"""RAG 检索器冒烟测试 —— 验证召回相关性（纯离线，无 LLM）。"""
from __future__ import annotations

from servicebot.knowledge import retriever


def test_invoice_query_hits_invoice_doc():
    hits = retriever.retrieve("发票怎么开具，需要多久", k=2)
    assert hits, "应至少召回一条"
    assert hits[0]["id"] == "kb_invoice"


def test_return_policy_query_in_top2():
    hits = retriever.retrieve("收货后想退换货，退换政策是什么", k=2)
    ids = [h["id"] for h in hits]
    assert "kb_return" in ids


def test_results_carry_score():
    hits = retriever.retrieve("退款多久到账", k=2)
    assert all("score" in h and 0 < h["score"] <= 1 for h in hits)


def test_punct_only_query_returns_empty():
    assert retriever.retrieve("！！！？？？", k=2) == []

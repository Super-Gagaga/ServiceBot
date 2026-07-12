"""SQLite 工单库 —— 建表、种子数据、CRUD、状态流转。

工单状态机：
    open ──► in_progress ──► pending_human ──► resolved ──► closed
                          └─► auto_resolved ──► resolved ──► closed

设计要点：
- 使用 sqlite3 标准库，零额外依赖。
- 线程安全：每个操作自行获取连接（check_same_thread=False）。
- 状态流转受 STATUS_TRANSITIONS 校验，非法流转抛错。
- 本模块是全项目唯一允许写 tickets 表的地方（单一数据入口）。
"""
from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime

from servicebot.config import settings

# 工单状态机：每个状态可达的下一状态集合
STATUS_TRANSITIONS = {
    "open":            {"in_progress"},
    "in_progress":     {"pending_human", "auto_resolved"},
    "pending_human":   {"resolved"},
    "auto_resolved":   {"resolved"},
    "resolved":        {"closed"},
    "closed":          set(),  # 终态
}

# 工单单号计数器锁（生成 T-yyyyMMdd-NNNN）
_seq_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# 连接 / 初始化
# --------------------------------------------------------------------------- #
def _conn() -> sqlite3.Connection:
    # db 文件可能落在 var/ 等尚未存在的目录里，先确保父目录存在
    db_dir = os.path.dirname(os.path.abspath(settings.db_path))
    os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(settings.db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row  # 结果按列名取
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """建表 + 写入种子数据（幂等，重复运行不重复插入）。"""
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id    TEXT PRIMARY KEY,
                product     TEXT NOT NULL,
                status      TEXT NOT NULL,
                logistics   TEXT,
                created_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tickets (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_no   TEXT UNIQUE NOT NULL,
                user_input  TEXT NOT NULL,
                intent      TEXT,
                severity    TEXT,
                order_id    TEXT,
                product     TEXT,
                description TEXT,
                contact     TEXT,
                status      TEXT NOT NULL DEFAULT 'open',
                resolution  TEXT,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(order_id)
            );
            """
        )

        # 种子订单（增强回复真实感）—— 仅在表为空时插入
        if cur.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0:
            seed = [
                ("ORD-1001", "无线蓝牙耳机", "已发货", "顺丰 SF1234567890，预计今日送达", "2026-08-10"),
                ("ORD-1002", "便携充电宝 20000mAh", "待发货", "预计 1-2 个工作日内发出", "2026-08-12"),
                ("ORD-1003", "智能手表", "已签收", "2026-08-08 由本人签收", "2026-08-05"),
                ("ORD-1004", "机械键盘", "运输中", "中通 ZT9876543210，预计 8/14 送达", "2026-08-11"),
                ("ORD-1005", "高清摄像头", "已退款", "退款已于 8/9 原路退回", "2026-08-06"),
            ]
            cur.executemany(
                "INSERT INTO orders (order_id, product, status, logistics, created_at) "
                "VALUES (?,?,?,?,?)",
                seed,
            )

        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# 工单号生成
# --------------------------------------------------------------------------- #
def next_ticket_no() -> str:
    """生成业务单号 T-yyyyMMdd-NNNN，NNNN 为当日序号。"""
    today = datetime.now().strftime("%Y%m%d")
    with _seq_lock:
        conn = _conn()
        try:
            cur = conn.cursor()
            # 当日已有多少张
            count = cur.execute(
                "SELECT COUNT(*) FROM tickets WHERE ticket_no LIKE ?", (f"T-{today}-%",)
            ).fetchone()[0]
            seq = count + 1
            ticket_no = f"T-{today}-{seq:04d}"
            # 占位插入，避免并发重复
            now = datetime.now().isoformat(timespec="seconds")
            cur.execute(
                "INSERT INTO tickets (ticket_no, user_input, status, created_at, updated_at) "
                "VALUES (?,?,?,?,?)",
                (ticket_no, "", "open", now, now),
            )
            conn.commit()
            return ticket_no
        finally:
            conn.close()


# --------------------------------------------------------------------------- #
# CRUD
# --------------------------------------------------------------------------- #
def fill_ticket(
    ticket_no: str,
    *,
    user_input: str,
    intent: str,
    severity: str,
    order_id: str | None,
    product: str | None,
    description: str | None,
    contact: str | None,
    status: str = "in_progress",
) -> None:
    """工单分类完成后，把意图/实体/状态回填到已占位的工单。"""
    now = datetime.now().isoformat(timespec="seconds")
    conn = _conn()
    try:
        conn.execute(
            """UPDATE tickets SET
                   user_input=?, intent=?, severity=?, order_id=?, product=?,
                   description=?, contact=?, status=?, updated_at=?
               WHERE ticket_no=?""",
            (user_input, intent, severity, order_id, product, description,
             contact, status, now, ticket_no),
        )
        conn.commit()
    finally:
        conn.close()


def update_status(ticket_no: str, new_status: str, resolution: str | None = None) -> None:
    """按状态机流转工单状态，非法流转抛 ValueError。

    幂等：若 new_status 与当前状态相同，视为无操作（直接返回）。
    这对 LangGraph HITL 很重要——含 interrupt() 的节点 resume 时会整体重跑，
    节点内若再次写入同一状态，幂等处理可避免"非法流转"误报。
    """
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT status FROM tickets WHERE ticket_no=?", (ticket_no,)
        ).fetchone()
        if row is None:
            raise ValueError(f"工单不存在: {ticket_no}")

        old = row["status"]
        if old == new_status:
            # 幂等：已是目标状态，仅可能更新 resolution
            if resolution is not None:
                now = datetime.now().isoformat(timespec="seconds")
                conn.execute(
                    "UPDATE tickets SET resolution=?, updated_at=? WHERE ticket_no=?",
                    (resolution, now, ticket_no),
                )
                conn.commit()
            return

        allowed = STATUS_TRANSITIONS.get(old, set())
        if new_status not in allowed:
            raise ValueError(
                f"非法状态流转: {old} → {new_status}（允许: {sorted(allowed) or '终态'}）"
            )

        now = datetime.now().isoformat(timespec="seconds")
        if resolution is not None:
            conn.execute(
                "UPDATE tickets SET status=?, resolution=?, updated_at=? WHERE ticket_no=?",
                (new_status, resolution, now, ticket_no),
            )
        else:
            conn.execute(
                "UPDATE tickets SET status=?, updated_at=? WHERE ticket_no=?",
                (new_status, now, ticket_no),
            )
        conn.commit()
    finally:
        conn.close()


def get_ticket(ticket_no: str) -> dict | None:
    """按单号取单。"""
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT * FROM tickets WHERE ticket_no=?", (ticket_no,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_tickets(limit: int = 50) -> list[dict]:
    """列出最近工单（按 id 倒序）。"""
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT * FROM tickets ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def lookup_order(order_id: str) -> dict | None:
    """查订单上下文，供回复节点使用。"""
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE order_id=?", (order_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# 模块导入即初始化（保证 cli / graph 首次运行库已就绪）
init_db()

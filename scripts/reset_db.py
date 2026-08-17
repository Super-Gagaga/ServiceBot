"""重建工单库 —— 删除现有 SQLite 文件并重新建表 / 写入种子数据。

同时清理 LangGraph 检查点库（var/checkpoints.db）：每轮对话一个新 thread_id，
检查点只增不减，这里提供统一的手动清理入口。

用法（仓库根目录）： python -m scripts.reset_db
"""
from __future__ import annotations

import os

from servicebot.config import settings
from servicebot.ticketing import repository


def main() -> None:
    path = settings.db_path
    if os.path.exists(path):
        os.remove(path)
        print(f"已删除旧库：{path}")
    repository.init_db()
    print(f"已重建空库（含订单种子数据）：{path}")

    ckpt_path = settings.checkpoint_db_path
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print(f"已删除检查点库：{ckpt_path}（下次启动图时自动重建）")


if __name__ == "__main__":
    main()

"""pytest 共享夹具 —— 在导入任何 servicebot 模块前隔离测试数据库。

DB_PATH 环境变量在 config 导入时读取（load_dotenv 不覆盖已存在的环境变量），
因此这里 setdefault 即可让测试库与开发库（var/tickets.db）互不干扰。
同理 RAG_PROVIDER 固定为 tfidf：测试不依赖 chromadb 安装、不碰嵌入 API、
不受开发机上是否跑过 build_kb.py 影响，行为完全确定且离线。
"""
from __future__ import annotations

import os
import tempfile

_TEST_DB = os.path.join(tempfile.gettempdir(), "servicebot_test.db")
_TEST_CHECKPOINT_DB = os.path.join(tempfile.gettempdir(), "servicebot_test_checkpoints.db")
_TEST_LOG_DIR = os.path.join(tempfile.gettempdir(), "servicebot_test_logs")
os.environ.setdefault("DB_PATH", _TEST_DB)
# 检查点库在 graph.py 导入时创建，同样必须先于 servicebot 导入设置
os.environ.setdefault("CHECKPOINT_DB_PATH", _TEST_CHECKPOINT_DB)
os.environ.setdefault("LOG_DIR", _TEST_LOG_DIR)
os.environ.setdefault("RAG_PROVIDER", "tfidf")

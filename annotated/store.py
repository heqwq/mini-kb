# ┌────────────────────────────────────────────────────────────────────┐
# │ store.py —— SQLite：只存文档元数据                                 │
# │ 谁调用我：main.py（init / add / list_docs / delete）                │
# │ 我调用谁：sqlite3（Python 标准库，不用装）                          │
# │ 改这里会影响：接口返回的文档列表；改表结构要删 data/app.db          │
# └────────────────────────────────────────────────────────────────────┘
"""SQLite：只存文档元数据；原文切片在向量库里。"""                  # 文件说明：这里管的是「有哪些文档」，不存向量
from __future__ import annotations                                  # 延迟类型注解

import sqlite3                                                      # Python 自带，不用装
from contextlib import closing                                      # closing：用完自动关连接

from .config import DB_PATH                                         # 数据库文件路径


def _conn() -> sqlite3.Connection:                                  # 内部工具函数：开一个连接
    conn = sqlite3.connect(DB_PATH)                                 # 连接 SQLite 文件
    conn.row_factory = sqlite3.Row                                  # 让查询结果能像字典一样用 row["title"] 取值
    return conn                                                     # 返回连接


def init() -> None:                                                 # 启动时调用：建表
    with closing(_conn()) as conn:                                  # 开连接，用完自动关
        conn.execute(                                               # 执行建表语句
            """
            CREATE TABLE IF NOT EXISTS documents (                  -- 表不存在才建，避免重复
                id         TEXT PRIMARY KEY,                        -- 文档ID，主键
                title      TEXT NOT NULL,                           -- 标题，不能为空
                visible_to TEXT NOT NULL DEFAULT 'public',          -- 谁能看，默认公开
                source     TEXT NOT NULL DEFAULT 'manual',          -- 来源（手工录入 / 上传文件名）
                content    TEXT NOT NULL,                           -- 原文
                chunks     INTEGER NOT NULL DEFAULT 0,              -- 切成几个块
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))   -- 创建时间，自动填
            )
            """
        )
        conn.commit()                                               # 提交事务，真正写进文件


def add(doc_id: str, title: str, content: str, visible_to: str, source: str, chunks: int) -> None:
    # ↑ 新增或覆盖一条文档记录
    with closing(_conn()) as conn:                                  # 开连接
        conn.execute(                                               # 执行插入
            "INSERT OR REPLACE INTO documents (id, title, content, visible_to, source, chunks) VALUES (?,?,?,?,?,?)",
            # ↑ INSERT OR REPLACE：主键已存在就覆盖，等价于「幂等更新」
            (doc_id, title, content, visible_to, source, chunks),   # 用参数化查询，避免 SQL 注入
        )
        conn.commit()                                               # 提交


def list_docs(role: str) -> list[dict]:                             # 按角色列文档
    sql = "SELECT id, title, visible_to, source, chunks, created_at FROM documents"   # 基础查询语句
    args: tuple = ()                                                # 参数容器，先空着
    if role != "admin":                                             # 非管理员
        sql += " WHERE visible_to IN (?, ?)"                        # 加过滤条件
        args = (role, "public")                                     # 只能看自己的 scope + public
    sql += " ORDER BY created_at DESC"                              # 按时间倒序，最新的在最前
    with closing(_conn()) as conn:                                  # 开连接
        return [dict(r) for r in conn.execute(sql, args).fetchall()]    # 执行、取全部、转成字典列表


def get(doc_id: str) -> dict | None:                                # 按 ID 查一篇
    with closing(_conn()) as conn:                                  # 开连接
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()   # 查一行
        return dict(row) if row else None                           # 有就转字典，没有返回 None


def delete(doc_id: str) -> bool:                                    # 删除一篇
    with closing(_conn()) as conn:                                  # 开连接
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))   # 执行删除
        conn.commit()                                               # 提交
        return cur.rowcount > 0                                     # 删到了就 True，没删到就 False

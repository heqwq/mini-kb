"""SQLite：只存文档元数据；原文切片在向量库里。"""
from __future__ import annotations

import sqlite3
from contextlib import closing

from .config import DB_PATH


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init() -> None:
    with closing(_conn()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id         TEXT PRIMARY KEY,
                title      TEXT NOT NULL,
                visible_to TEXT NOT NULL DEFAULT 'public',
                source     TEXT NOT NULL DEFAULT 'manual',
                content    TEXT NOT NULL,
                chunks     INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            )
            """
        )
        conn.commit()


def add(doc_id: str, title: str, content: str, visible_to: str, source: str, chunks: int) -> None:
    with closing(_conn()) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO documents (id, title, content, visible_to, source, chunks) VALUES (?,?,?,?,?,?)",
            (doc_id, title, content, visible_to, source, chunks),
        )
        conn.commit()


def list_docs(role: str) -> list[dict]:
    sql = "SELECT id, title, visible_to, source, chunks, created_at FROM documents"
    args: tuple = ()
    if role != "admin":
        sql += " WHERE visible_to IN (?, ?)"
        args = (role, "public")
    sql += " ORDER BY created_at DESC"
    with closing(_conn()) as conn:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]


def get(doc_id: str) -> dict | None:
    with closing(_conn()) as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None


def delete(doc_id: str) -> bool:
    with closing(_conn()) as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        conn.commit()
        return cur.rowcount > 0

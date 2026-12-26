"""权限：角色 → 可见范围 → Chroma 过滤条件。

设计要点：**在检索这一层过滤，不是查回来再筛。**
否则 top-k 里大部分是无权限的块，筛完就剩一两条，召回严重不足。
"""
from __future__ import annotations

from fastapi import Header, HTTPException

from .config import ROLES

PUBLIC = "public"


def get_role(x_role: str = Header(default=PUBLIC, description="角色：public / finance / hr / admin")) -> str:
    """从请求头 X-Role 取角色，默认 public。"""
    role = (x_role or PUBLIC).strip().lower()
    if role not in ROLES:
        raise HTTPException(status_code=400, detail=f"未知角色：{role}，可选 {sorted(ROLES)}")
    return role


def visible_scopes(role: str) -> list[str]:
    """这个角色能看到哪些 scope。admin 不受限。"""
    if role == "admin":
        return []
    return sorted({role, PUBLIC})


def chroma_filter(role: str) -> dict | None:
    """转成 Chroma 的 where 条件；admin 返回 None 表示不过滤。"""
    scopes = visible_scopes(role)
    if not scopes:
        return None
    return {"visible_to": {"$in": scopes}}

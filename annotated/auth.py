# ┌────────────────────────────────────────────────────────────────────┐
# │ auth.py —— 权限翻译：角色 → Chroma 的 where 条件                   │
# │ 谁调用我：main.py（get_role 作为 Depends）、rag.py（chroma_filter） │
# │ 我调用谁：config.ROLES                                             │
# │ 改这里会影响：所有检索能看到的范围                                  │
# └────────────────────────────────────────────────────────────────────┘
"""权限：角色 → 可见范围 → Chroma 过滤条件。

设计要点：**在检索这一层过滤，不是查回来再筛。**
否则 top-k 里大部分是无权限的块，筛完就剩一两条，召回严重不足。
"""                                                              # 文件说明：这文件只管权限判断，不干别的
from __future__ import annotations                               # 延迟类型注解

from fastapi import Header, HTTPException                        # Header：从请求头取参数；HTTPException：抛 HTTP 错误
from .config import ROLES                                        # 导入角色名单

PUBLIC = "public"                                                # 所有人可见的 scope 名字，后面多处复用


def get_role(x_role: str = Header(default=PUBLIC, description="角色：public / finance / hr / admin")) -> str:
    # ↑ 定义 FastAPI 依赖：从请求头 X-Role 取值；没传就默认 public
    """从请求头 X-Role 取角色，默认 public。"""
    role = (x_role or PUBLIC).strip().lower()                    # 去掉空格、转小写；空值兜底成 public
    if role not in ROLES:                                        # 如果传了个系统不认识的角色
        raise HTTPException(status_code=400, detail=f"未知角色：{role}，可选 {sorted(ROLES)}")   # 直接 400，把可选值告诉他
    return role                                                  # 合法就返回这个角色


def visible_scopes(role: str) -> list[str]:                      # 输入角色，输出它能看的 scope 列表
    """这个角色能看到哪些 scope。admin 不受限。"""
    if role == "admin":                                          # 管理员
        return []                                                # 返回空列表，约定空 = 不过滤（后面 chroma_filter 会用到）
    return sorted({role, PUBLIC})                                # 普通角色：自己的 scope + public；sorted 只为输出稳定


def chroma_filter(role: str) -> dict | None:                     # 把角色翻译成 Chroma 的 where 条件
    """转成 Chroma 的 where 条件；admin 返回 None 表示不过滤。"""
    scopes = visible_scopes(role)                                # 先算出可见范围
    if not scopes:                                               # 空列表 = admin
        return None                                              # 返回 None，调用方就不会传 filter
    return {"visible_to": {"$in": scopes}}                       # 转换成查询语法：visible_to 在这些值里

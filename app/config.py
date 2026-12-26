"""配置：从环境变量 / .env 读取，全部集中在这里。"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def _load_env(path: Path) -> None:
    """极简 .env 读取：KEY=VALUE 一行一条，已存在的环境变量优先。"""
    if not path.is_file():
        return
    # 用 utf-8-sig 读：记事本保存的 .env 带 BOM，不去掉会导致第一个 key 读不到
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env(BASE_DIR / ".env")

DATA_DIR.mkdir(exist_ok=True)

# ---- 模型 ----
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
API_BASE = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# ---- 存储 ----
DB_PATH = DATA_DIR / "app.db"
CHROMA_DIR = DATA_DIR / "chroma"

# ---- RAG 参数 ----
EMBED_DIM = int(os.getenv("EMBED_DIM", "512"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))
TOP_K = int(os.getenv("TOP_K", "8"))
FINAL_K = int(os.getenv("FINAL_K", "4"))

# ---- 权限 ----
ROLES = {"public", "finance", "hr", "admin"}

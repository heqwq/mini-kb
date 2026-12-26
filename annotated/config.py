# ┌────────────────────────────────────────────────────────────────────┐
# │ config.py —— 全局配置                                              │
# │ 谁调用我：所有文件（from . import config）                          │
# │ 我调用谁：无（只读环境变量和 .env）                                 │
# │ 改这里会影响：所有文件的默认行为                                    │
# └────────────────────────────────────────────────────────────────────┘
"""配置：从环境变量 / .env 读取，全部集中在这里。"""          # 文件说明：整个项目的配置入口
from __future__ import annotations                              # 让类型注解延迟求值，好处是能直接写 list[str]

import os                                                       # 读环境变量用
from pathlib import Path                                        # 处理文件路径

BASE_DIR = Path(__file__).resolve().parent.parent               # __file__=本文件；.parent=app/；再.parent=项目根 mini-kb
DATA_DIR = BASE_DIR / "data"                                    # 数据目录 = 根目录/data，存 SQLite 和向量库


def _load_env(path: Path) -> None:                              # 定义函数：把 .env 读进环境变量；-> None 表示不返回东西
    """极简 .env 读取：KEY=VALUE 一行一条，已存在的环境变量优先。"""   # 文档字符串
    if not path.is_file():                                      # 文件不存在的话
        return                                                  # 直接返回，什么也不做
    # 用 utf-8-sig 读：记事本保存的 .env 带 BOM，不去掉会导致第一个 key 读不到
    for line in path.read_text(encoding="utf-8-sig").splitlines():   # 读整个文件 → 按行切开 → 逐行循环
        line = line.strip()                                     # 去掉这行首尾的空格和换行
        if not line or line.startswith("#") or "=" not in line: # 空行 / 注释行 / 没有等号的行
            continue                                            # 跳过这三类，不处理
        k, v = line.split("=", 1)                               # 按「第一个」等号切成 key 和 value（值里还有=也不怕）
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))   # 写进环境变量：已存在就不覆盖，去掉两边的引号


_load_env(BASE_DIR / ".env")                                    # 模块被 import 时立刻执行：把 .env 灌进环境变量

DATA_DIR.mkdir(exist_ok=True)                                   # 建 data 目录；已存在不报错

# ---- 模型 ----                                                 #
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")                     # 读 API key，没配就是空字符串
API_BASE = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")   # 接口地址；改成内网地址就能切本地模型
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")            # 模型名

# ---- 存储 ----                                                 #
DB_PATH = DATA_DIR / "app.db"                                   # SQLite 文件路径（存文档元数据）
CHROMA_DIR = DATA_DIR / "chroma"                                # Chroma 持久化目录（存向量）

# ---- RAG 参数 ----                                             #
EMBED_DIM = int(os.getenv("EMBED_DIM", "512"))                  # 向量维度：512 个数表示一段文本
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))                # 每块最多 300 字
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))            # 相邻块重叠 40 字，防止句子被切断
TOP_K = int(os.getenv("TOP_K", "8"))                            # 召回阶段取 8 个候选
FINAL_K = int(os.getenv("FINAL_K", "4"))                        # 重排之后留给模型 4 个

# ---- 权限 ----                                                 #
ROLES = {"public", "finance", "hr", "admin"}                    # 系统里所有合法角色；用来校验请求头

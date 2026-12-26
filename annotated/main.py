# ┌────────────────────────────────────────────────────────────────────┐
# │ main.py —— 接口层：把下面几块拼起来                                 │
# │ 谁调用我：uvicorn（HTTP 请求打进来）                                │
# │ 我调用谁：auth（角色）、rag（检索）、llm（重排+生成）、store（元数据）│
# │ 改这里会影响：所有接口的行为                                        │
# └────────────────────────────────────────────────────────────────────┘
"""Mini KB：带权限和溯源的知识库问答。

接口：
  POST /api/documents          新增文档（JSON）
  POST /api/documents/upload   上传 .txt / .md
  GET  /api/documents          文档列表（按角色过滤）
  DELETE /api/documents/{id}   删除（仅 admin）
  POST /api/ask                问答（按角色检索 + 重排 + 带引用）
  GET  /api/health             健康检查
  GET  /                       一个极简网页，方便手动试
"""                                                                  # 文件头：把 6 个接口先列清楚
from __future__ import annotations                                   # 延迟类型注解，能直接写 list[str]

import uuid                                                          # 生成随机 ID（文档 ID 用）
from contextlib import asynccontextmanager                           # 把生成器变成「启动/关闭」钩子

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
# ↑ Depends=依赖注入；FastAPI=应用类；File/Form=表单上传；HTTPException=抛错；Request=拿全局对象；UploadFile=上传文件
from fastapi.responses import HTMLResponse                           # 返回 HTML 网页
from pydantic import BaseModel, Field                               # 数据模型 + 字段约束

from . import config, store                                          # 配置 / SQLite 操作
from . import llm as llm_mod                                         # 起别名，避免和下面的变量 llm 撞名
from .auth import get_role                                           # 从请求头取角色
from .rag import RagService                                          # 向量库服务


# --------------------------------------------------------------------------- #
# 请求 / 响应模型
# --------------------------------------------------------------------------- #
class DocCreate(BaseModel):                                          # 「新增文档」请求体的形状
    title: str = Field(min_length=1, max_length=200)                 # 标题：1~200 字，超了自动 422
    content: str = Field(min_length=1, max_length=50000)             # 正文：1~5 万字
    visible_to: str = Field(default="public", description="public / finance / hr")   # 谁能看，默认 public
    source: str = Field(default="manual", max_length=50)             # 来源，默认 manual


class AskRequest(BaseModel):                                         # 「提问」请求体的形状
    question: str = Field(min_length=1, max_length=500)              # 问题：1~500 字
    use_rerank: bool = True                                          # 要不要重排，默认要
    k: int | None = Field(default=None, ge=1, le=20)                 # 召回几个，1~20，不传就用默认 8


# --------------------------------------------------------------------------- #
# 启动
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):                                    # ⭐ 应用生命周期：启动时跑 yield 前，关闭时跑 yield 后
    store.init()                                                     # 建表（已存在就跳过）
    app.state.rag = RagService()                                     # 建向量库服务，存进全局仓库
    app.state.llm = llm_mod.build_llm()                              # 建模型客户端，也存进去（没 key 是 None）
    yield                                                            # ⭐ 从这里开始「应用运行中」，yield 后面是关闭时的清理


app = FastAPI(                                                       # 创建应用
    title="Mini KB",                                                 # 文档标题
    version="1.0.0",                                                 # 版本
    description="带权限控制与引用溯源的知识库问答",                       # 描述
    lifespan=lifespan,                                               # 绑定上面的生命周期
)


def get_rag(request: Request) -> RagService:                         # 依赖：拿到向量库服务
    rag = getattr(request.app.state, "rag", None)                    # 从全局仓库取；取不到给 None（不抛 AttributeError）
    if rag is None:                                                  # 真没有
        raise HTTPException(status_code=503, detail="向量库尚未初始化")   # 503 = 服务没准备好
    return rag                                                       # 有就返回


def get_llm(request: Request):                                       # 依赖：拿到模型客户端
    llm = getattr(request.app.state, "llm", None)                    # 同上
    if llm is None:                                                  # 没配 key 时是 None
        raise HTTPException(
            status_code=503,
            detail="未配置 DEEPSEEK_API_KEY：复制 .env.example 为 .env 并填入 key 后重启",   # 告诉他怎么解决
        )
    return llm


def check_scope(visible_to: str, role: str) -> str:                  # 校验「可见范围」合不合法
    scope = (visible_to or "public").strip().lower()                 # 空值兜底 public，去空格转小写
    if scope not in config.ROLES - {"admin"}:                        # ROLES 去掉 admin 后剩下的就是可选范围
        raise HTTPException(status_code=400, detail=f"未知可见范围：{scope}")   # 不在范围内 → 400
    # 只有 admin 能发布非 public 的文档
    if scope != "public" and role != "admin":                        # 想发 finance 但自己不是 admin
        raise HTTPException(status_code=403, detail="只有 admin 能发布非 public 的文档")   # 403 = 没权限
    return scope                                                     # 合法就返回规范化的 scope


# --------------------------------------------------------------------------- #
# 文档
# --------------------------------------------------------------------------- #
@app.post("/api/documents", status_code=201)                         # 注册接口：POST /api/documents，成功返回 201
async def create_document(                                           # 处理函数
    payload: DocCreate,                                              # 请求体（FastAPI 自动解析 JSON）
    role: str = Depends(get_role),                                   # 角色（从请求头 X-Role 取）
    rag: RagService = Depends(get_rag),                              # 向量库服务
):
    scope = check_scope(payload.visible_to, role)                    # 先校验权限
    doc_id = uuid.uuid4().hex[:12]                                   # 生成 12 位随机 ID
    chunks = rag.add_document(doc_id, payload.title, payload.content, scope)   # ⭐ 切片 + 向量化 + 存 Chroma
    store.add(doc_id, payload.title, payload.content, scope, payload.source, chunks)   # 再存 SQLite 元数据
    return {"id": doc_id, "title": payload.title, "visible_to": scope, "chunks": chunks}   # 返回结果


@app.post("/api/documents/upload", status_code=201)                  # 注册：上传文件接口
async def upload_document(
    file: UploadFile = File(...),                                    # 上传的文件（multipart）
    title: str = Form(default=""),                                   # 标题（表单字段，可不填）
    visible_to: str = Form(default="public"),                        # 可见范围（表单字段）
    role: str = Depends(get_role),                                   # 角色
    rag: RagService = Depends(get_rag),                              # 向量库
):
    scope = check_scope(visible_to, role)                            # 校验权限
    raw = await file.read()                                          # 读出文件全部字节
    if len(raw) > 2 * 1024 * 1024:                                   # 超过 2MB
        raise HTTPException(status_code=413, detail="文件不能超过 2 MB")   # 413 = 内容太大
    try:
        text = raw.decode("utf-8")                                   # 字节转文本
    except UnicodeDecodeError as exc:                                # 不是 UTF-8
        raise HTTPException(status_code=400, detail="只支持 UTF-8 文本文件（.txt / .md）") from exc
    if not text.strip():                                             # 全是空白
        raise HTTPException(status_code=400, detail="文件内容为空")

    doc_id = uuid.uuid4().hex[:12]                                   # 生成 ID
    doc_title = title.strip() or (file.filename or "未命名")           # 标题优先级：表单填的 > 文件名 > 未命名
    chunks = rag.add_document(doc_id, doc_title, text, scope)        # 入库到向量库
    store.add(doc_id, doc_title, text, scope, file.filename or "upload", chunks)   # 入库到 SQLite
    return {"id": doc_id, "title": doc_title, "visible_to": scope, "chunks": chunks}


@app.get("/api/documents")                                           # 注册：查列表
async def list_documents(role: str = Depends(get_role)):             # 只依赖角色
    return store.list_docs(role)                                     # SQLite 里按角色过滤后返回


@app.delete("/api/documents/{doc_id}", status_code=204)              # 注册：删除，{doc_id} 是路径参数
async def delete_document(doc_id: str, role: str = Depends(get_role), rag: RagService = Depends(get_rag)):
    if role != "admin":                                              # 只有管理员能删
        raise HTTPException(status_code=403, detail="只有 admin 能删除文档")
    if not store.delete(doc_id):                                     # 先删 SQLite；没删到说明文档不存在
        raise HTTPException(status_code=404, detail=f"文档不存在：{doc_id}")
    rag.delete_document(doc_id)                                      # 再删向量库里的块


# --------------------------------------------------------------------------- #
# 问答
# --------------------------------------------------------------------------- #
@app.post("/api/ask")                                                # 注册：问答接口（核心）
async def ask(
    payload: AskRequest,                                             # 请求体
    role: str = Depends(get_role),                                   # 角色
    rag: RagService = Depends(get_rag),                              # 向量库
    llm=Depends(get_llm),                                            # 模型（没配 key 会 503）
):
    hits = rag.retrieve(payload.question, role, k=payload.k)         # ⭐ 第一步：召回（带权限过滤）
    if not hits:                                                     # 一个都没召回
        return {
            "answer": "在你当前权限范围内没有检索到相关内容。",             # 明确说没查到
            "citations": [],                                          # 没有引用
            "role": role,
            "rerank_used": False,
        }

    rerank_used = False                                              # 记录有没有真的重排
    if payload.use_rerank and len(hits) > 1:                         # 要重排 且 候选多于 1 个
        hits = await llm_mod.rerank(llm, payload.question, hits, config.FINAL_K)   # ⭐ 第二步：重排取前 4
        rerank_used = True                                           # 标记已重排
    else:
        hits = hits[: config.FINAL_K]                                # 不重排就直接取前 4（向量顺序）

    content = await llm_mod.answer(llm, payload.question, hits)       # ⭐ 第三步：生成答案
    citations = [                                                    # 组装引用列表（服务端自己生成，不靠模型）
        {
            "index": i + 1,                                          # 编号，和 prompt 里的 [1][2] 对应
            "title": h["title"],                                     # 来自哪篇文档
            "doc_id": h["doc_id"],                                   # 文档 ID
            "chunk": h["chunk"],                                     # 第几块
            "visible_to": h["visible_to"],                           # 这条的可见范围
            "score": h["score"],                                     # 向量相似度
            "rerank_score": h.get("rerank_score"),                   # 重排分（没重排就是 None）
        }
        for i, h in enumerate(hits)                                  # 逐个候选组装
    ]
    return {"answer": content, "citations": citations, "role": role, "rerank_used": rerank_used}


@app.get("/api/health")                                              # 注册：健康检查
async def health(rag: RagService = Depends(get_rag)):
    return {
        "status": "ok",                                              # 服务活着
        "chunks": rag.count(),                                       # 库里有多少块
        "llm_ready": bool(getattr(app.state, "llm", None)),          # 模型配没配
        "roles": sorted(config.ROLES),                               # 支持哪些角色
    }


# --------------------------------------------------------------------------- #
# 极简网页（手动试）
# --------------------------------------------------------------------------- #
# 下面是给浏览器用的测试页：一个下拉选角色、一个输入框、一个按钮。
# 它通过 fetch 调上面那几个接口（注意请求头里带了 X-Role）。
# 这不是重点，看不懂可以跳过。
PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Mini KB</title>
<style>
body{font-family:-apple-system,"Microsoft YaHei",sans-serif;max-width:820px;margin:32px auto;padding:0 16px;color:#1f2328}
h1{font-size:20px} .row{display:flex;gap:8px;margin:12px 0}
input,textarea,select,button{font-size:14px;padding:8px;border:1px solid #d0d7de;border-radius:6px}
textarea{width:100%;height:90px} button{background:#2f5597;color:#fff;border:none;cursor:pointer}
button:hover{background:#25457c} pre{background:#f6f8fa;padding:12px;border-radius:6px;white-space:pre-wrap;line-height:1.6}
.role{font-weight:600} cite{color:#57606a;font-size:12px;display:block;margin-top:4px}
</style></head><body>
<h1>Mini KB · 知识库问答</h1>
<div class="row">
  <select id="role"><option>public</option><option>finance</option><option>hr</option><option>admin</option></select>
  <input id="q" style="flex:1" placeholder="问点什么，例如：报销标准是多少？">
  <button onclick="ask()">提问</button>
</div>
<div class="row"><button onclick="check()">看健康状态</button><button onclick="docs()">看文档列表</button></div>
<pre id="out">准备好了。</pre>
<script>
const out=document.getElementById('out');
const role=()=>document.getElementById('role').value;
async function ask(){
  out.textContent='思考中…';
  const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json','X-Role':role()},body:JSON.stringify({question:document.getElementById('q').value})});
  const d=await r.json();
  if(!r.ok){out.textContent=JSON.stringify(d,null,2);return;}
  let s=d.answer+"\\n\\n—— 引用 ——\\n";
  (d.citations||[]).forEach(c=>{s+=`[${c.index}] 《${c.title}》第${c.chunk+1}段 (相似度 ${c.score}, 重排 ${c.rerank_score})\\n`;});
  s+=`\\n角色=${d.role}  重排=${d.rerank_used}`;
  out.textContent=s;
}
async function check(){const r=await fetch('/api/health');out.textContent=JSON.stringify(await r.json(),null,2);}
async function docs(){const r=await fetch('/api/documents',{headers:{'X-Role':role()}});out.textContent=JSON.stringify(await r.json(),null,2);}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)   # 根路径直接返回上面那页
async def index() -> str:
    return PAGE                                                      # 返回 HTML 字符串

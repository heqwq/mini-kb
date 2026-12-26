"""Mini KB：带权限和溯源的知识库问答。

接口：
  POST /api/documents          新增文档（JSON）
  POST /api/documents/upload   上传 .txt / .md
  GET  /api/documents          文档列表（按角色过滤）
  DELETE /api/documents/{id}   删除（仅 admin）
  POST /api/ask                问答（按角色检索 + 重排 + 带引用）
  GET  /api/health             健康检查
  GET  /                       一个极简网页，方便手动试
"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import config, store
from . import llm as llm_mod
from .auth import get_role
from .rag import RagService


# --------------------------------------------------------------------------- #
# 请求 / 响应模型
# --------------------------------------------------------------------------- #
class DocCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=50000)
    visible_to: str = Field(default="public", description="public / finance / hr")
    source: str = Field(default="manual", max_length=50)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    use_rerank: bool = True
    k: int | None = Field(default=None, ge=1, le=20)


# --------------------------------------------------------------------------- #
# 启动
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    store.init()
    app.state.rag = RagService()
    app.state.llm = llm_mod.build_llm()
    yield


app = FastAPI(
    title="Mini KB",
    version="1.0.0",
    description="带权限控制与引用溯源的知识库问答",
    lifespan=lifespan,
)


def get_rag(request: Request) -> RagService:
    rag = getattr(request.app.state, "rag", None)
    if rag is None:
        raise HTTPException(status_code=503, detail="向量库尚未初始化")
    return rag


def get_llm(request: Request):
    llm = getattr(request.app.state, "llm", None)
    if llm is None:
        raise HTTPException(
            status_code=503,
            detail="未配置 DEEPSEEK_API_KEY：复制 .env.example 为 .env 并填入 key 后重启",
        )
    return llm


def check_scope(visible_to: str, role: str) -> str:
    scope = (visible_to or "public").strip().lower()
    if scope not in config.ROLES - {"admin"}:
        raise HTTPException(status_code=400, detail=f"未知可见范围：{scope}")
    # 只有 admin 能发布非 public 的文档
    if scope != "public" and role != "admin":
        raise HTTPException(status_code=403, detail="只有 admin 能发布非 public 的文档")
    return scope


# --------------------------------------------------------------------------- #
# 文档
# --------------------------------------------------------------------------- #
@app.post("/api/documents", status_code=201)
async def create_document(
    payload: DocCreate,
    role: str = Depends(get_role),
    rag: RagService = Depends(get_rag),
):
    scope = check_scope(payload.visible_to, role)
    doc_id = uuid.uuid4().hex[:12]
    chunks = rag.add_document(doc_id, payload.title, payload.content, scope)
    store.add(doc_id, payload.title, payload.content, scope, payload.source, chunks)
    return {"id": doc_id, "title": payload.title, "visible_to": scope, "chunks": chunks}


@app.post("/api/documents/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    visible_to: str = Form(default="public"),
    role: str = Depends(get_role),
    rag: RagService = Depends(get_rag),
):
    scope = check_scope(visible_to, role)
    raw = await file.read()
    if len(raw) > 2 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="文件不能超过 2 MB")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="只支持 UTF-8 文本文件（.txt / .md）") from exc
    if not text.strip():
        raise HTTPException(status_code=400, detail="文件内容为空")

    doc_id = uuid.uuid4().hex[:12]
    doc_title = title.strip() or (file.filename or "未命名")
    chunks = rag.add_document(doc_id, doc_title, text, scope)
    store.add(doc_id, doc_title, text, scope, file.filename or "upload", chunks)
    return {"id": doc_id, "title": doc_title, "visible_to": scope, "chunks": chunks}


@app.get("/api/documents")
async def list_documents(role: str = Depends(get_role)):
    return store.list_docs(role)


@app.delete("/api/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: str, role: str = Depends(get_role), rag: RagService = Depends(get_rag)):
    if role != "admin":
        raise HTTPException(status_code=403, detail="只有 admin 能删除文档")
    if not store.delete(doc_id):
        raise HTTPException(status_code=404, detail=f"文档不存在：{doc_id}")
    rag.delete_document(doc_id)


# --------------------------------------------------------------------------- #
# 问答
# --------------------------------------------------------------------------- #
@app.post("/api/ask")
async def ask(
    payload: AskRequest,
    role: str = Depends(get_role),
    rag: RagService = Depends(get_rag),
    llm=Depends(get_llm),
):
    hits = rag.retrieve(payload.question, role, k=payload.k)
    if not hits:
        return {
            "answer": "在你当前权限范围内没有检索到相关内容。",
            "citations": [],
            "role": role,
            "rerank_used": False,
        }

    rerank_used = False
    if payload.use_rerank and len(hits) > 1:
        hits = await llm_mod.rerank(llm, payload.question, hits, config.FINAL_K)
        rerank_used = True
    else:
        hits = hits[: config.FINAL_K]

    content = await llm_mod.answer(llm, payload.question, hits)
    citations = [
        {
            "index": i + 1,
            "title": h["title"],
            "doc_id": h["doc_id"],
            "chunk": h["chunk"],
            "visible_to": h["visible_to"],
            "score": h["score"],
            "rerank_score": h.get("rerank_score"),
        }
        for i, h in enumerate(hits)
    ]
    return {"answer": content, "citations": citations, "role": role, "rerank_used": rerank_used}


@app.get("/api/health")
async def health(rag: RagService = Depends(get_rag)):
    return {
        "status": "ok",
        "chunks": rag.count(),
        "llm_ready": bool(getattr(app.state, "llm", None)),
        "roles": sorted(config.ROLES),
    }


# --------------------------------------------------------------------------- #
# 极简网页（手动试）
# --------------------------------------------------------------------------- #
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


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> str:
    return PAGE

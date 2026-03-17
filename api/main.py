from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.config import load_settings
from api.db import (
    AppDB,
    add_chunks,
    add_document,
    add_interaction,
    get_recent_chat,
    init_db,
    list_users,
    log_chat_message,
    upsert_user,
)
from api.llm import LLMError, build_llm
from api.models import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
    UserCreate,
)
from api.rag_agent import RAGAgent
from embeddings.embedder import Embedder, EmbedderConfig
from ingestion.chunker import chunk_text
from ingestion.loaders import load_document
from api.embedded_vector_store import EmbeddedVectorStore
from vector_db.endee_client import EndeeClient, EndeeConfig, EndeeError


settings = load_settings()
db = AppDB(settings.app_db_path)
init_db(db)

embedder = Embedder(EmbedderConfig(model_name=settings.embedding_model, normalize=True))
# Vector DB backend:
# - remote: Endee server via HTTP
# - embedded: Endee-like index inside this API (SQLite + NumPy)
embedded_store = EmbeddedVectorStore(db=db)
# Keep Endee calls snappy; when Endee is down, we don't want /health to hang.
remote_endee = EndeeClient(
    EndeeConfig(base_url=settings.endee_url, auth_token=settings.endee_auth_token, timeout_s=2.0)
)


def _vector_backend():
    if settings.vector_backend == "embedded":
        return embedded_store
    return remote_endee


vector_db = _vector_backend()
try:
    llm = build_llm(
        provider=settings.llm_provider,
        openai_api_key=settings.openai_api_key,
        openai_model=settings.openai_model,
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
    )
except LLMError as e:
    llm = None  # validated on request

rag = None  # built lazily when llm exists


app = FastAPI(title="KnowledgeDock API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    try:
        endee_health = vector_db.health()
    except Exception as e:
        endee_health = {"status": "error", "detail": str(e)}
    return {
        "status": "ok",
        "vector_db": endee_health,
        "vector_backend": settings.vector_backend,
        "embedding_dim": embedder.dim,
        "llm_provider": settings.llm_provider,
        "openai_key_present": bool(settings.openai_api_key),
        "openai_key_len": len(settings.openai_api_key or ""),
    }


@app.get("/users")
def get_users() -> List[Dict[str, Any]]:
    return list_users(db)


@app.post("/users")
def create_user(req: UserCreate) -> Dict[str, Any]:
    upsert_user(db, user_id=req.user_id, display_name=req.display_name)
    return {"ok": True}


def _ensure_index(index_name: str) -> None:
    try:
        vector_db.create_index(
            index_name=index_name, dim=embedder.dim, space_type="cosine", precision="int16"
        )
    except EndeeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Create index failed: {e}")


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    user_id: str = Form(...),
    index_name: str = Form(settings.default_endee_index),
    file: UploadFile = File(...),
) -> IngestResponse:
    _ensure_index(index_name)

    tmp_dir = Path("./data/uploads")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}_{file.filename}"
    content = await file.read()
    tmp_path.write_bytes(content)

    doc = load_document(tmp_path, content_type=file.content_type)
    doc_id = uuid.uuid4().hex

    chunks = chunk_text(doc.text, chunk_size=900, chunk_overlap=150)
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in the uploaded file.")

    # Store doc/chunks in app DB
    add_document(db, doc_id=doc_id, user_id=user_id, index_name=index_name, filename=doc.filename, content_type=doc.content_type)

    chunk_rows = []
    chunk_texts = []
    chunk_ids = []
    for i, c in enumerate(chunks):
        chunk_id = uuid.uuid4().hex
        chunk_ids.append(chunk_id)
        chunk_texts.append(c.text)
        chunk_rows.append((chunk_id, doc_id, user_id, index_name, i, c.text, c.start_char, c.end_char))
    add_chunks(db, rows=chunk_rows)

    # Embed and upsert into Endee
    vectors = embedder.embed_texts(chunk_texts)
    payloads = []
    for chunk_id, ctext, vec in zip(chunk_ids, chunk_texts, vectors):
        meta = {
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "user_id": user_id,
            "source": doc.filename,
            "text": ctext,
        }
        # Endee stores `meta` as bytes; we send JSON string.
        payloads.append(
            {
                "id": chunk_id,
                "vector": vec,
                "meta": json.dumps(meta),
                # Endee filter is JSON string; used for server-side payload filtering.
                "filter": json.dumps({"user_id": user_id, "doc_id": doc_id, "source": doc.filename}),
            }
        )

    try:
        vector_db.insert_vectors(index_name=index_name, vectors=payloads)
    except EndeeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return IngestResponse(doc_id=doc_id, index_name=index_name, chunks_added=len(chunks))


@app.post("/search", response_model=SearchResponse)
def semantic_search(req: SearchRequest) -> SearchResponse:
    try:
        _ensure_index(req.index_name)
        qv = embedder.embed_text(req.query)
        results = vector_db.search(
            index_name=req.index_name,
            query_vector=qv,
            k=req.k,
            filter_array=[{"user_id": {"$eq": req.user_id}}],
        )
    except EndeeError as e:
        # Most common cause: Endee isn't running / is unreachable
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"/search failed: {e}")

    hits = []
    for r in results:
        meta = (r.get("meta") or {}) if isinstance(r.get("meta"), dict) else {}
        hits.append(
            {
                "chunk_id": str(meta.get("chunk_id") or r.get("id")),
                "doc_id": str(meta.get("doc_id") or "unknown"),
                "source": str(meta.get("source") or "unknown"),
                "similarity": float(r.get("similarity") or 0.0),
                "preview": (str(meta.get("text") or "")[:320] + "…") if meta.get("text") else "",
            }
        )

    return SearchResponse(query=req.query, hits=hits)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    global rag
    _ensure_index(req.index_name)
    # Retrieval-only mode (no LLM): return the top matching chunks with citations.
    if llm is None:
        qv = embedder.embed_text(req.message)
        try:
            results = vector_db.search(
                index_name=req.index_name,
                query_vector=qv,
                k=8,
                filter_array=[{"user_id": {"$eq": req.user_id}}],
            )
        except EndeeError as e:
            raise HTTPException(status_code=503, detail=str(e))
        hits = []
        lines = ["I’m running in **retrieval-only mode** (no OpenAI/Ollama). Here are the most relevant matches:\n"]
        preview_chars = 900
        for i, r in enumerate(results[:6], start=1):
            meta = (r.get("meta") or {}) if isinstance(r.get("meta"), dict) else {}
            chunk_id = str(meta.get("chunk_id") or r.get("id"))
            doc_id = str(meta.get("doc_id") or "unknown")
            source = str(meta.get("source") or "unknown")
            similarity = float(r.get("similarity") or 0.0)
            text = str(meta.get("text") or "")
            preview = (text[:preview_chars] + ("…" if len(text) > preview_chars else "")) if text else ""
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "source": source,
                    "similarity": similarity,
                    "preview": preview,
                }
            )
            if preview:
                lines.append(f"[{i}] `{source}` (sim={similarity:.3f})\n{preview}\n")

        answer = "\n".join(lines).strip()
        return ChatResponse(answer=answer, rewritten_query=req.message, sources=hits)
    if rag is None:
        rag = RAGAgent(db=db, endee=vector_db, embedder=embedder, llm=llm)

    # store user message
    log_chat_message(
        db,
        msg_id=uuid.uuid4().hex,
        user_id=req.user_id,
        index_name=req.index_name,
        role="user",
        content=req.message,
    )

    try:
        out = rag.answer(user_id=req.user_id, index_name=req.index_name, question=req.message)
    except EndeeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    # store assistant message
    log_chat_message(
        db,
        msg_id=uuid.uuid4().hex,
        user_id=req.user_id,
        index_name=req.index_name,
        role="assistant",
        content=out["answer"],
    )

    return ChatResponse(**out)


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> Dict[str, Any]:
    add_interaction(
        db,
        interaction_id=uuid.uuid4().hex,
        user_id=req.user_id,
        index_name=req.index_name,
        chunk_id=req.chunk_id,
        action=req.action,
    )
    return {"ok": True}


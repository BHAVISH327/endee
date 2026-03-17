from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from api.db import AppDB, get_recent_chat, get_user_chunk_affinity
from api.llm import ChatMessage, LLM
from embeddings.embedder import Embedder
from typing import Protocol


class VectorSearchBackend(Protocol):
    def search(
        self,
        *,
        index_name: str,
        query_vector: List[float],
        k: int,
        filter_array: Optional[List[Dict[str, Any]]] = None,
        include_vectors: bool = False,
        ef: int = 0,
        filter_params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]: ...


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    similarity: float
    text: str
    source: str
    doc_id: str


def _safe_meta(item: Dict[str, Any]) -> Dict[str, Any]:
    meta = item.get("meta")
    return meta if isinstance(meta, dict) else {}


def _build_filter(user_id: str) -> List[Dict[str, Any]]:
    # Only retrieve vectors belonging to this app-user_id.
    return [{"user_id": {"$eq": user_id}}]


def _format_context(chunks: List[RetrievedChunk]) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        lines.append(f"[{i}] source={c.source} doc_id={c.doc_id} chunk_id={c.chunk_id}\n{c.text}")
    return "\n\n".join(lines)


class RAGAgent:
    """
    Agentic workflow:
      1) Rewrite query into a retrieval-focused query (optional)
      2) Retrieve top-k from Endee with metadata filter
      3) Personalize ranking with per-user affinity signals
      4) Synthesize answer with citations
    """

    def __init__(
        self,
        *,
        db: AppDB,
        endee: VectorSearchBackend,
        embedder: Embedder,
        llm: LLM,
    ):
        self.db = db
        self.endee = endee
        self.embedder = embedder
        self.llm = llm

    def _rewrite_query(self, *, user_id: str, index_name: str, question: str) -> str:
        history = get_recent_chat(self.db, user_id=user_id, index_name=index_name, limit=8)
        msgs: List[ChatMessage] = [
            ChatMessage(
                role="system",
                content=(
                    "Rewrite the user's question into a concise search query for retrieving relevant technical "
                    "documentation passages. Keep product names, error codes, and version numbers. Output ONLY the query."
                ),
            )
        ]
        for h in history[-6:]:
            msgs.append(ChatMessage(role=h["role"], content=h["content"]))
        msgs.append(ChatMessage(role="user", content=question))
        try:
            rewritten = self.llm.chat(messages=msgs, temperature=0.0)
            return rewritten.strip() or question
        except Exception:
            return question

    def retrieve(
        self,
        *,
        user_id: str,
        index_name: str,
        query: str,
        k: int = 8,
    ) -> List[RetrievedChunk]:
        qv = self.embedder.embed_text(query)
        results = self.endee.search(
            index_name=index_name,
            query_vector=qv,
            k=k,
            filter_array=_build_filter(user_id),
            include_vectors=False,
            ef=0,
            filter_params={"prefilter_threshold": 1000, "boost_percentage": 25},
        )

        affinity = get_user_chunk_affinity(self.db, user_id=user_id, index_name=index_name)

        # Lightweight rerank: similarity + affinity_boost
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for r in results:
            meta = _safe_meta(r)
            chunk_id = str(meta.get("chunk_id") or r.get("id") or "")
            score = float(r.get("similarity") or 0.0) + float(affinity.get(chunk_id, 0.0)) * 0.05
            scored.append((score, r))
        scored.sort(key=lambda x: x[0], reverse=True)

        chunks: List[RetrievedChunk] = []
        for _, r in scored:
            meta = _safe_meta(r)
            text = str(meta.get("text") or "")
            if not text:
                continue
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id") or r.get("id")),
                    similarity=float(r.get("similarity") or 0.0),
                    text=text,
                    source=str(meta.get("source") or meta.get("filename") or "unknown"),
                    doc_id=str(meta.get("doc_id") or "unknown"),
                )
            )
        return chunks

    def answer(
        self,
        *,
        user_id: str,
        index_name: str,
        question: str,
    ) -> Dict[str, Any]:
        rewritten = self._rewrite_query(user_id=user_id, index_name=index_name, question=question)
        chunks = self.retrieve(user_id=user_id, index_name=index_name, query=rewritten, k=10)
        context = _format_context(chunks[:6])

        history = get_recent_chat(self.db, user_id=user_id, index_name=index_name, limit=10)
        msgs: List[ChatMessage] = [
            ChatMessage(
                role="system",
                content=(
                    "You are KnowledgeDock, a precise technical assistant. "
                    "Use ONLY the provided context to answer. If context is insufficient, say what is missing. "
                    "Cite sources like [1], [2] matching the context blocks. Keep answers concise and actionable."
                ),
            ),
            ChatMessage(role="system", content=f"Context:\n{context}" if context else "Context: (empty)"),
        ]
        for h in history[-6:]:
            msgs.append(ChatMessage(role=h["role"], content=h["content"]))
        msgs.append(ChatMessage(role="user", content=question))

        answer_text = self.llm.chat(messages=msgs, temperature=0.2)

        return {
            "answer": answer_text,
            "rewritten_query": rewritten,
            "sources": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "source": c.source,
                    "similarity": c.similarity,
                    "preview": (c.text[:240] + ("…" if len(c.text) > 240 else "")),
                }
                for c in chunks[:6]
            ],
        }


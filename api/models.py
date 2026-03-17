from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class UserCreate(BaseModel):
    user_id: str = Field(..., min_length=2, max_length=64)
    display_name: str = Field(..., min_length=1, max_length=128)


class IngestResponse(BaseModel):
    doc_id: str
    index_name: str
    chunks_added: int


class SearchRequest(BaseModel):
    user_id: str
    index_name: str
    query: str
    k: int = 8


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    similarity: float
    preview: str


class SearchResponse(BaseModel):
    query: str
    hits: List[SearchHit]


class ChatRequest(BaseModel):
    user_id: str
    index_name: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    rewritten_query: str
    sources: List[SearchHit]


class FeedbackRequest(BaseModel):
    user_id: str
    index_name: str
    chunk_id: str
    action: str = Field(..., pattern="^(click|upvote|downvote)$")


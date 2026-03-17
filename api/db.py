from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS users (
  user_id TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  index_name TEXT NOT NULL,
  filename TEXT NOT NULL,
  content_type TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY(user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  index_name TEXT NOT NULL,
  ord INTEGER NOT NULL,
  text TEXT NOT NULL,
  start_char INTEGER NOT NULL,
  end_char INTEGER NOT NULL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY(doc_id) REFERENCES documents(doc_id),
  FOREIGN KEY(user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS chat_messages (
  msg_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  index_name TEXT NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY(user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS interactions (
  interaction_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  index_name TEXT NOT NULL,
  chunk_id TEXT NOT NULL,
  action TEXT NOT NULL, -- click|upvote|downvote
  created_at INTEGER NOT NULL,
  FOREIGN KEY(user_id) REFERENCES users(user_id),
  FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id)
);

-- Embedded vector store (Endee-like) for no-server mode
CREATE TABLE IF NOT EXISTS embedded_indexes (
  index_name TEXT PRIMARY KEY,
  dim INTEGER NOT NULL,
  space_type TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS embedded_vectors (
  index_name TEXT NOT NULL,
  id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  doc_id TEXT,
  source TEXT,
  meta_json TEXT NOT NULL,   -- JSON string
  filter_json TEXT NOT NULL, -- JSON string
  vector_json TEXT NOT NULL, -- JSON string array of floats (normalized)
  created_at INTEGER NOT NULL,
  PRIMARY KEY(index_name, id)
);

CREATE INDEX IF NOT EXISTS embedded_vectors_lookup
  ON embedded_vectors(index_name, user_id);
"""


@dataclass
class AppDB:
  path: str

  def connect(self) -> sqlite3.Connection:
      con = sqlite3.connect(self.path, check_same_thread=False)
      con.row_factory = sqlite3.Row
      return con


def init_db(db: AppDB) -> None:
    con = db.connect()
    try:
        con.executescript(SCHEMA_SQL)
        con.commit()
    finally:
        con.close()


def now_ts() -> int:
    return int(time.time())


def upsert_user(db: AppDB, *, user_id: str, display_name: str) -> None:
    con = db.connect()
    try:
        con.execute(
            "INSERT INTO users(user_id, display_name, created_at) VALUES(?,?,?) "
            "ON CONFLICT(user_id) DO UPDATE SET display_name=excluded.display_name",
            (user_id, display_name, now_ts()),
        )
        con.commit()
    finally:
        con.close()


def list_users(db: AppDB) -> List[Dict[str, Any]]:
    con = db.connect()
    try:
        rows = con.execute("SELECT user_id, display_name, created_at FROM users ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def add_document(
    db: AppDB,
    *,
    doc_id: str,
    user_id: str,
    index_name: str,
    filename: str,
    content_type: str,
) -> None:
    con = db.connect()
    try:
        con.execute(
            "INSERT INTO documents(doc_id, user_id, index_name, filename, content_type, created_at) "
            "VALUES(?,?,?,?,?,?)",
            (doc_id, user_id, index_name, filename, content_type, now_ts()),
        )
        con.commit()
    finally:
        con.close()


def add_chunks(
    db: AppDB,
    *,
    rows: List[Tuple[str, str, str, str, int, str, int, int]],
) -> None:
    """
    rows: (chunk_id, doc_id, user_id, index_name, ord, text, start_char, end_char)
    """
    con = db.connect()
    try:
        con.executemany(
            "INSERT INTO chunks(chunk_id, doc_id, user_id, index_name, ord, text, start_char, end_char, created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            [(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], now_ts()) for r in rows],
        )
        con.commit()
    finally:
        con.close()


def get_chunk_texts(db: AppDB, *, chunk_ids: List[str]) -> Dict[str, str]:
    if not chunk_ids:
        return {}
    con = db.connect()
    try:
        q = "SELECT chunk_id, text FROM chunks WHERE chunk_id IN ({})".format(
            ",".join("?" for _ in chunk_ids)
        )
        rows = con.execute(q, chunk_ids).fetchall()
        return {r["chunk_id"]: r["text"] for r in rows}
    finally:
        con.close()


def log_chat_message(db: AppDB, *, msg_id: str, user_id: str, index_name: str, role: str, content: str) -> None:
    con = db.connect()
    try:
        con.execute(
            "INSERT INTO chat_messages(msg_id, user_id, index_name, role, content, created_at) VALUES(?,?,?,?,?,?)",
            (msg_id, user_id, index_name, role, content, now_ts()),
        )
        con.commit()
    finally:
        con.close()


def get_recent_chat(
    db: AppDB, *, user_id: str, index_name: str, limit: int = 10
) -> List[Dict[str, Any]]:
    con = db.connect()
    try:
        rows = con.execute(
            "SELECT role, content, created_at FROM chat_messages WHERE user_id=? AND index_name=? "
            "ORDER BY created_at DESC LIMIT ?",
            (user_id, index_name, limit),
        ).fetchall()
        items = [dict(r) for r in rows]
        items.reverse()
        return items
    finally:
        con.close()


def add_interaction(db: AppDB, *, interaction_id: str, user_id: str, index_name: str, chunk_id: str, action: str) -> None:
    con = db.connect()
    try:
        con.execute(
            "INSERT INTO interactions(interaction_id, user_id, index_name, chunk_id, action, created_at) "
            "VALUES(?,?,?,?,?,?)",
            (interaction_id, user_id, index_name, chunk_id, action, now_ts()),
        )
        con.commit()
    finally:
        con.close()


def get_user_chunk_affinity(
    db: AppDB, *, user_id: str, index_name: str
) -> Dict[str, float]:
    """
    Simple personalization signal: upvotes boost, downvotes penalize, clicks slight boost.
    Returns chunk_id -> affinity score.
    """
    con = db.connect()
    try:
        rows = con.execute(
            "SELECT chunk_id, action, COUNT(*) as c FROM interactions "
            "WHERE user_id=? AND index_name=? GROUP BY chunk_id, action",
            (user_id, index_name),
        ).fetchall()
        scores: Dict[str, float] = {}
        for r in rows:
            action = r["action"]
            c = int(r["c"])
            w = 0.0
            if action == "upvote":
                w = 1.5
            elif action == "downvote":
                w = -2.0
            elif action == "click":
                w = 0.25
            scores[r["chunk_id"]] = scores.get(r["chunk_id"], 0.0) + w * c
        return scores
    finally:
        con.close()


from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from api.db import AppDB, now_ts


class EmbeddedVectorStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbeddedVectorStoreConfig:
    max_candidates: int = 5000  # safety guard per query


class EmbeddedVectorStore:
    """
    Endee-like vector index embedded inside the API process.

    - Persistence: SQLite (same `APP_DB_PATH`)
    - Search: brute-force cosine similarity (assumes embeddings are normalized)

    This is meant for local development / portfolios / small datasets.
    For production scale, run Endee as a separate service.
    """

    def __init__(self, *, db: AppDB, cfg: EmbeddedVectorStoreConfig | None = None):
        self.db = db
        self.cfg = cfg or EmbeddedVectorStoreConfig()

    def health(self) -> Dict[str, Any]:
        # Always healthy if DB file is accessible
        return {"status": "ok", "mode": "embedded"}

    def create_index(
        self,
        *,
        index_name: str,
        dim: int,
        space_type: str = "cosine",
        precision: str = "float32",
        **_: Any,
    ) -> None:
        if space_type != "cosine":
            raise EmbeddedVectorStoreError("Embedded mode supports only space_type='cosine'.")
        con = self.db.connect()
        try:
            con.execute(
                "INSERT INTO embedded_indexes(index_name, dim, space_type, created_at) VALUES(?,?,?,?) "
                "ON CONFLICT(index_name) DO UPDATE SET dim=excluded.dim, space_type=excluded.space_type",
                (index_name, int(dim), space_type, now_ts()),
            )
            con.commit()
        finally:
            con.close()

    def insert_vectors(self, *, index_name: str, vectors: Iterable[Dict[str, Any]]) -> None:
        rows = []
        for v in vectors:
            vid = str(v.get("id") or "")
            if not vid:
                raise EmbeddedVectorStoreError("Vector missing 'id'.")
            meta_json = v.get("meta")
            if not isinstance(meta_json, str):
                meta_json = json.dumps(meta_json or {})
            filter_json = v.get("filter")
            if not isinstance(filter_json, str):
                filter_json = json.dumps(filter_json or {})
            vec = v.get("vector")
            if not isinstance(vec, list) or not vec:
                raise EmbeddedVectorStoreError("Vector missing 'vector' list.")

            meta = json.loads(meta_json) if meta_json else {}
            user_id = str(meta.get("user_id") or "")
            doc_id = str(meta.get("doc_id") or "") if meta.get("doc_id") is not None else None
            source = str(meta.get("source") or "") if meta.get("source") is not None else None
            if not user_id:
                # App relies on per-user filtering; enforce it in embedded mode too
                raise EmbeddedVectorStoreError("Vector meta must include user_id.")

            # Ensure float32 and normalized (embedder usually returns normalized already)
            arr = np.asarray(vec, dtype=np.float32)
            n = float(np.linalg.norm(arr))
            if n > 0 and abs(n - 1.0) > 1e-3:
                arr = arr / n

            rows.append(
                (
                    index_name,
                    vid,
                    user_id,
                    doc_id,
                    source,
                    meta_json,
                    filter_json,
                    json.dumps(arr.tolist()),
                    now_ts(),
                )
            )

        con = self.db.connect()
        try:
            con.executemany(
                "INSERT INTO embedded_vectors(index_name, id, user_id, doc_id, source, meta_json, filter_json, vector_json, created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(index_name, id) DO UPDATE SET "
                "user_id=excluded.user_id, doc_id=excluded.doc_id, source=excluded.source, "
                "meta_json=excluded.meta_json, filter_json=excluded.filter_json, vector_json=excluded.vector_json",
                rows,
            )
            con.commit()
        finally:
            con.close()

    def search(
        self,
        *,
        index_name: str,
        query_vector: List[float],
        k: int,
        filter_array: Optional[List[Dict[str, Any]]] = None,
        include_vectors: bool = False,
        **_: Any,
    ) -> List[Dict[str, Any]]:
        # We only implement the app's needed filter: [{"user_id":{"$eq": "..."}}, ...]
        user_id: Optional[str] = None
        if filter_array:
            for f in filter_array:
                if "user_id" in f and isinstance(f["user_id"], dict) and "$eq" in f["user_id"]:
                    user_id = str(f["user_id"]["$eq"])
                    break

        con = self.db.connect()
        try:
            if user_id:
                rows = con.execute(
                    "SELECT id, meta_json, filter_json, vector_json FROM embedded_vectors "
                    "WHERE index_name=? AND user_id=? LIMIT ?",
                    (index_name, user_id, int(self.cfg.max_candidates)),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT id, meta_json, filter_json, vector_json FROM embedded_vectors "
                    "WHERE index_name=? LIMIT ?",
                    (index_name, int(self.cfg.max_candidates)),
                ).fetchall()
        finally:
            con.close()

        if not rows:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if qn > 0 and abs(qn - 1.0) > 1e-3:
            q = q / qn

        ids: List[str] = []
        metas: List[Dict[str, Any]] = []
        filters: List[str] = []
        mat = np.zeros((len(rows), len(q)), dtype=np.float32)

        for i, r in enumerate(rows):
            ids.append(r["id"])
            meta_json = r["meta_json"]
            try:
                metas.append(json.loads(meta_json))
            except Exception:
                metas.append({"raw_meta": meta_json})
            filters.append(r["filter_json"])
            vec = json.loads(r["vector_json"])
            mat[i, :] = np.asarray(vec, dtype=np.float32)

        sims = (mat @ q).astype(np.float32)
        topk = int(min(max(k, 0), len(ids)))
        if topk == 0:
            return []

        idx = np.argpartition(-sims, kth=topk - 1)[:topk]
        idx = idx[np.argsort(-sims[idx])]

        out: List[Dict[str, Any]] = []
        for j in idx:
            item = {
                "id": ids[int(j)],
                "similarity": float(sims[int(j)]),
                "filter": filters[int(j)],
                "meta": metas[int(j)],
                "vector": mat[int(j), :].tolist() if include_vectors else None,
            }
            out.append(item)
        return out


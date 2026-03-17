from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import msgpack
import requests


class EndeeError(RuntimeError):
    pass


@dataclass(frozen=True)
class EndeeConfig:
    base_url: str
    auth_token: Optional[str] = None
    timeout_s: float = 30.0


class EndeeClient:
    """
    Minimal HTTP client for Endee OSS server (port 8080 by default).

    Endpoints used are implemented in `endee/src/main.cpp`:
      - POST /api/v1/index/create
      - GET  /api/v1/index/list
      - POST /api/v1/index/{index_name}/vector/insert
      - POST /api/v1/index/{index_name}/search  (msgpack response)
    """

    def __init__(self, cfg: EndeeConfig):
        self._cfg = cfg

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h: Dict[str, str] = {}
        if self._cfg.auth_token:
            h["Authorization"] = self._cfg.auth_token
        if extra:
            h.update(extra)
        return h

    def health(self) -> Dict[str, Any]:
        try:
            r = requests.get(f"{self._cfg.base_url}/api/v1/health", timeout=self._cfg.timeout_s)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            raise EndeeError(f"Endee health check failed: {e}") from e

    def list_indexes(self) -> Dict[str, Any]:
        try:
            r = requests.get(
                f"{self._cfg.base_url}/api/v1/index/list",
                headers=self._headers(),
                timeout=self._cfg.timeout_s,
            )
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            raise EndeeError(f"List indexes failed: {e}") from e

    def create_index(
        self,
        *,
        index_name: str,
        dim: int,
        space_type: str = "cosine",
        precision: str = "int16",
        m: int = 16,
        ef_con: int = 200,
        size_in_millions: int = 1,
    ) -> None:
        payload = {
            "index_name": index_name,
            "dim": dim,
            "space_type": space_type,
            "precision": precision,
            "M": m,
            "ef_con": ef_con,
            "size_in_millions": size_in_millions,
        }
        try:
            r = requests.post(
                f"{self._cfg.base_url}/api/v1/index/create",
                headers=self._headers({"Content-Type": "application/json"}),
                data=json.dumps(payload),
                timeout=self._cfg.timeout_s,
            )
        except requests.RequestException as e:
            raise EndeeError(f"Create index failed (connection): {e}") from e
        if r.status_code == 409:
            # already exists
            return
        if not r.ok:
            raise EndeeError(f"Create index failed: {r.status_code} {r.text}")

    def insert_vectors(
        self,
        *,
        index_name: str,
        vectors: Iterable[Dict[str, Any]],
    ) -> None:
        try:
            r = requests.post(
                f"{self._cfg.base_url}/api/v1/index/{index_name}/vector/insert",
                headers=self._headers({"Content-Type": "application/json"}),
                data=json.dumps(list(vectors)),
                timeout=self._cfg.timeout_s,
            )
        except requests.RequestException as e:
            raise EndeeError(f"Insert vectors failed (connection): {e}") from e
        if not r.ok:
            raise EndeeError(f"Insert vectors failed: {r.status_code} {r.text}")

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
    ) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "k": k,
            "vector": query_vector,
            "include_vectors": include_vectors,
        }
        if ef:
            payload["ef"] = ef
        if filter_array is not None:
            # Endee expects "filter" as a JSON string, which is then parsed server-side.
            payload["filter"] = json.dumps(filter_array)
        if filter_params:
            payload["filter_params"] = filter_params

        try:
            r = requests.post(
                f"{self._cfg.base_url}/api/v1/index/{index_name}/search",
                headers=self._headers({"Content-Type": "application/json"}),
                data=json.dumps(payload),
                timeout=self._cfg.timeout_s,
            )
        except requests.RequestException as e:
            raise EndeeError(f"Search failed (connection): {e}") from e
        if not r.ok:
            raise EndeeError(f"Search failed: {r.status_code} {r.text}")
        if r.headers.get("Content-Type", "").startswith("application/msgpack"):
            obj = msgpack.unpackb(r.content, raw=False)
        else:
            # Some errors might come back as JSON text
            raise EndeeError(f"Unexpected response type: {r.headers.get('Content-Type')}")

        # ResultSet = { "results": [ { similarity, id, meta, filter, norm, vector } ... ] }
        results = obj.get("results") if isinstance(obj, dict) else None
        if results is None:
            # In some msgpack bindings it may come as {'results': [...]} but could also be list
            if isinstance(obj, list):
                results = obj
            else:
                results = []

        out: List[Dict[str, Any]] = []
        for item in results:
            meta_raw = item.get("meta")
            meta_json: Optional[Dict[str, Any]] = None
            if isinstance(meta_raw, (bytes, bytearray)):
                try:
                    meta_json = json.loads(meta_raw.decode("utf-8", errors="replace"))
                except Exception:
                    meta_json = {"raw_meta": meta_raw.decode("utf-8", errors="replace")}
            out.append(
                {
                    "id": item.get("id"),
                    "similarity": float(item.get("similarity", 0.0)),
                    "filter": item.get("filter"),
                    "meta": meta_json,
                    "vector": item.get("vector") if include_vectors else None,
                }
            )
        return out

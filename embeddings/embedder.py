from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class EmbedderConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    normalize: bool = True


class Embedder:
    def __init__(self, cfg: EmbedderConfig):
        self.cfg = cfg
        self._model = SentenceTransformer(cfg.model_name)

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        emb = self._model.encode(
            texts,
            normalize_embeddings=self.cfg.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if isinstance(emb, np.ndarray):
            return emb.astype(np.float32).tolist()
        return [np.asarray(x, dtype=np.float32).tolist() for x in emb]

    def embed_text(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

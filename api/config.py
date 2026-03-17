from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    endee_url: str
    endee_auth_token: Optional[str]
    vector_backend: str  # "remote" (Endee server) or "embedded" (in-API)
    embedding_model: str
    app_db_path: str
    default_endee_index: str

    llm_provider: str
    openai_api_key: Optional[str]
    openai_model: str
    ollama_base_url: str
    ollama_model: str


def load_settings() -> Settings:
    # Override existing env vars so local `.env` always wins during dev.
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(dotenv_path=repo_root / ".env", override=True)

    endee_url = os.getenv("ENDEE_URL", "http://localhost:8080").rstrip("/")
    endee_auth_token = os.getenv("ENDEE_AUTH_TOKEN") or None
    vector_backend = os.getenv("VECTOR_BACKEND", "remote").strip().lower()
    embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    app_db_path = os.getenv("APP_DB_PATH", "./data/app.db")
    default_endee_index = os.getenv("DEFAULT_ENDEE_INDEX", "kb_copilot")

    llm_provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    openai_api_key = os.getenv("OPENAI_API_KEY") or None
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    # Ensure db directory exists
    Path(app_db_path).parent.mkdir(parents=True, exist_ok=True)

    return Settings(
        endee_url=endee_url,
        endee_auth_token=endee_auth_token,
        vector_backend=vector_backend,
        embedding_model=embedding_model,
        app_db_path=app_db_path,
        default_endee_index=default_endee_index,
        llm_provider=llm_provider,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
    )


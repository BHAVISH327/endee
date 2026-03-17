from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import requests


Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


class LLMError(RuntimeError):
    pass


class LLM:
    def chat(self, *, messages: List[ChatMessage], temperature: float = 0.2) -> str:
        raise NotImplementedError


class OllamaLLM(LLM):
    def __init__(self, *, base_url: str, model: str, timeout_s: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def chat(self, *, messages: List[ChatMessage], temperature: float = 0.2) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "options": {"temperature": temperature},
            "stream": False,
        }
        r = requests.post(
            f"{self.base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=self.timeout_s,
        )
        if not r.ok:
            raise LLMError(f"Ollama error: {r.status_code} {r.text}")
        data = r.json()
        msg = data.get("message") or {}
        return (msg.get("content") or "").strip()


class OpenAILLM(LLM):
    """
    Uses OpenAI Chat Completions API compatible endpoint.
    Requires `OPENAI_API_KEY`.
    """

    def __init__(self, *, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    def chat(self, *, messages: List[ChatMessage], temperature: float = 0.2) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        r = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            data=json.dumps(payload),
            timeout=60.0,
        )
        if not r.ok:
            raise LLMError(f"OpenAI error: {r.status_code} {r.text}")
        data = r.json()
        return (data["choices"][0]["message"]["content"] or "").strip()


def build_llm(
    *,
    provider: str,
    openai_api_key: Optional[str],
    openai_model: str,
    ollama_base_url: str,
    ollama_model: str,
) -> LLM:
    p = provider.strip().lower()
    if p == "openai":
        if not openai_api_key:
            raise LLMError("LLM_PROVIDER=openai but OPENAI_API_KEY is missing.")
        return OpenAILLM(api_key=openai_api_key, model=openai_model)
    if p == "ollama":
        return OllamaLLM(base_url=ollama_base_url, model=ollama_model)
    raise LLMError("Unsupported LLM_PROVIDER. Use 'openai' or 'ollama'.")


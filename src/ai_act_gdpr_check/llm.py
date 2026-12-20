"""One small interface for the chat models: the local one (Ollama) and Azure OpenAI.

Both are called at temperature 0. With a JSON schema, both are asked for structured output, so the rest
of the code does not need to know which model answered. Choose with AICHECK_LLM=ollama (default) or azure.

Azure OpenAI is opt-in and kept safe by default:
- the endpoint must be https;
- the key is read from a file (AZURE_OPENAI_API_KEY_FILE) that only its owner may read (chmod 600),
  never from an environment variable or the .env file;
- use only invented or anonymised descriptions with a cloud model, and a deployment in an EU region.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx

from .config import check_service_url
from .errors import ConfigError

AZURE_API_VERSION = "2024-10-21"


class ChatModel(Protocol):
    name: str

    def chat(self, system: str, user: str, schema: dict | None = None) -> "Reply": ...


@dataclass
class Reply:
    text: str
    stats: dict = field(default_factory=dict)


@dataclass
class OllamaChat:
    url: str
    model: str
    client: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=600))

    @property
    def name(self) -> str:
        return self.model

    def chat(self, system: str, user: str, schema: dict | None = None) -> Reply:
        body = {"model": self.model, "stream": False, "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema is not None:
            body["format"] = schema
        resp = self.client.post(f"{self.url}/api/chat", json=body)
        resp.raise_for_status()
        data = resp.json()
        ns = 1e9
        return Reply(data["message"]["content"], {
            "prompt_tokens": data.get("prompt_eval_count"),
            "prompt_seconds": round(data.get("prompt_eval_duration", 0) / ns, 1),
            "answer_tokens": data.get("eval_count"),
            "answer_seconds": round(data.get("eval_duration", 0) / ns, 1),
            "total_seconds": round(data.get("total_duration", 0) / ns, 1),
        })


@dataclass
class AzureChat:
    endpoint: str
    deployment: str
    api_key: str = field(repr=False)
    api_version: str = AZURE_API_VERSION
    client: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=120))

    @property
    def name(self) -> str:
        return f"azure:{self.deployment}"

    def chat(self, system: str, user: str, schema: dict | None = None) -> Reply:
        body: dict = {"temperature": 0,
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "form", "schema": schema, "strict": False}}
        url = f"{self.endpoint}/openai/deployments/{self.deployment}/chat/completions"
        resp = self.client.post(url, params={"api-version": self.api_version}, json=body,
                                headers={"api-key": self.api_key})
        if resp.status_code >= 400:
            # the body can name the cause (for example content filtering); never the request or the key
            raise httpx.HTTPStatusError(f"Azure OpenAI returned {resp.status_code}", request=resp.request,
                                        response=resp)
        data = resp.json()
        usage = data.get("usage") or {}
        return Reply(data["choices"][0]["message"]["content"] or "", {
            "prompt_tokens": usage.get("prompt_tokens"),
            "answer_tokens": usage.get("completion_tokens"),
        })


def read_key_file(path: str | None, name: str) -> str:
    """A key from a file that only its owner can read; refuses anything group- or world-readable."""
    if not path:
        raise ConfigError(f"{name} is not set")
    p = Path(path).expanduser()
    try:
        mode = p.stat().st_mode
        key = p.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError(f"{name} cannot be read: {p}") from exc
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise ConfigError(f"{name} must be readable by its owner only (chmod 600 {p})")
    if len(key) < 16:
        raise ConfigError(f"the key in {name} looks too short")
    return key


def make_chat(settings, client: httpx.Client | None = None) -> ChatModel:
    """The model chosen by AICHECK_LLM."""
    choice = os.environ.get("AICHECK_LLM", "ollama").strip().lower()
    if choice == "ollama":
        return OllamaChat(settings.ollama_url, settings.ollama_model, client or httpx.Client(timeout=600))
    if choice == "azure":
        e = os.environ.get
        endpoint = e("AZURE_OPENAI_ENDPOINT", "")
        if not endpoint.startswith("https://"):
            raise ConfigError("AZURE_OPENAI_ENDPOINT must be an https:// address")
        deployment = e("AZURE_OPENAI_DEPLOYMENT", "")
        if not deployment:
            raise ConfigError("AZURE_OPENAI_DEPLOYMENT is not set (the name of your model deployment)")
        return AzureChat(check_service_url(endpoint, "AZURE_OPENAI_ENDPOINT"), deployment,
                         read_key_file(e("AZURE_OPENAI_API_KEY_FILE"), "AZURE_OPENAI_API_KEY_FILE"),
                         e("AZURE_OPENAI_API_VERSION", AZURE_API_VERSION), client or httpx.Client(timeout=120))
    raise ConfigError(f"AICHECK_LLM must be 'ollama' or 'azure'; got {choice!r}")

"""The search-and-answer service behind the CLI and the HTTP API, built once and reused."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from .answer import Answer, ask
from .config import Settings
from .retrieve import Retriever
from .store import Hit, Store


@dataclass
class Service:
    settings: Settings
    store: Store
    retriever: Retriever
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=600))

    def search(self, question: str, k: int) -> list[Hit]:
        return self.retriever.search(question, k)

    def ask(self, question: str, k: int) -> Answer:
        hits = self.search(question, k)
        return ask(question, hits, self.settings.ollama_url, self.settings.ollama_model, client=self.http)

    def health(self) -> dict:
        """Which dependencies answer right now; never raises."""
        status = {"qdrant": False, "collection": self.store.collection, "chunks": 0,
                  "ollama": False, "model": self.settings.ollama_model}
        try:
            status["chunks"] = self.store.count()
            status["qdrant"] = True
        except Exception:
            pass
        try:
            tags = self.http.get(f"{self.settings.ollama_url}/api/tags", timeout=3).json()
            status["ollama"] = True
            status["model_pulled"] = any(m.get("name") == self.settings.ollama_model for m in tags.get("models", []))
        except Exception:
            pass
        return status

    def close(self) -> None:
        self.http.close()

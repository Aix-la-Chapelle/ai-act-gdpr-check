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
        from .answer import ask_with
        from .llm import OllamaChat
        from .telemetry import TracedChat, record

        chat = TracedChat(OllamaChat(self.settings.ollama_url, self.settings.ollama_model, self.http), "answer")
        from .faithfulness import CoverageScorer

        reranker = getattr(self.retriever, "reranker", None)
        scorer = {"off": None, "coverage": CoverageScorer()}.get(self.settings.support_scorer, None)
        if self.settings.support_scorer not in ("off", "coverage") and reranker is not None \
                and reranker.key == self.settings.support_scorer:
            scorer = reranker  # reuse the loaded model; the API loads no second one
        ans = ask_with(question, hits, chat, scorer=scorer)
        record(operation="answer_check", model=chat.name, refused=ans.refused, citations_ok=ans.citations_ok)
        return ans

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

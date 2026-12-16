"""One search pipeline for search, eval and ask: a mode, optionally followed by reranking."""

from __future__ import annotations

from .errors import ConfigError
from .rerank import Reranker, rerank
from .store import MODES, Hit, Store

STRATEGIES = (*MODES, "hybrid+rerank")


class Retriever:
    def __init__(self, store: Store, strategy: str = "hybrid", reranker: Reranker | None = None,
                 candidates: int = 20):
        if strategy not in STRATEGIES:
            raise ConfigError(f"unknown strategy {strategy!r}; choose one of: {', '.join(STRATEGIES)}")
        if strategy.endswith("+rerank") and reranker is None:
            raise ConfigError("strategy hybrid+rerank needs a reranker")
        self.store, self.strategy, self.reranker, self.candidates = store, strategy, reranker, candidates

    @property
    def name(self) -> str:
        return f"{self.strategy}:{self.reranker.key}" if self.strategy.endswith("+rerank") else self.strategy

    def search(self, question: str, k: int) -> list[Hit]:
        if self.strategy.endswith("+rerank"):
            pool = self.store.search(question, max(k, self.candidates), "hybrid", self.candidates)
            return rerank(self.reranker, question, pool, k)
        return self.store.search(question, k, self.strategy, self.candidates)

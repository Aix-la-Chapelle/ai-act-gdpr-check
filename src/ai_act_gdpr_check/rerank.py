"""Re-order search candidates with a small cross-encoder that reads question and chunk together."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from .embed import document_text
from .errors import ConfigError
from .store import Hit

RERANKERS: dict[str, tuple[str, int, str]] = {
    # key: (Hugging Face model, size in MB, licence)
    "minilm-l6": ("Xenova/ms-marco-MiniLM-L-6-v2", 80, "Apache-2.0"),
    "minilm-l12": ("Xenova/ms-marco-MiniLM-L-12-v2", 120, "Apache-2.0"),
    "jina-tiny": ("jinaai/jina-reranker-v1-tiny-en", 130, "Apache-2.0"),
}


class Reranker(Protocol):
    key: str

    def scores(self, question: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, key: str, cache_dir: Path = Path("models")):
        if key not in RERANKERS:
            raise ConfigError(f"unknown reranker {key!r}; choose one of: {', '.join(RERANKERS)}")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.key = key
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextCrossEncoder(model_name=RERANKERS[key][0], cache_dir=str(cache_dir / "fastembed"))

    def scores(self, question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(question, texts)]


def rerank(reranker: Reranker, question: str, hits: list[Hit], k: int) -> list[Hit]:
    if not hits:
        return []
    scores = reranker.scores(question, [document_text(h.chunk) for h in hits])
    ranked = sorted(zip(hits, scores), key=lambda p: p[1], reverse=True)
    return [Hit(h.chunk, s) for h, s in ranked[:k]]

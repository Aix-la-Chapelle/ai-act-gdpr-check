"""Open embedding models from Hugging Face, run on the CPU with fastembed (ONNX, no PyTorch).

Query and document prefixes follow each model's card; fastembed does not add them.
Models are downloaded once into models/ (ignored by git), without a Hugging Face account.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .errors import ConfigError

BGE_QUERY = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class ModelInfo:
    key: str
    hf_name: str
    dim: int
    size_mb: int
    licence: str
    query_prefix: str = ""
    doc_prefix: str = ""


MODELS: dict[str, ModelInfo] = {
    m.key: m
    for m in [
        ModelInfo("minilm", "sentence-transformers/all-MiniLM-L6-v2", 384, 90, "Apache-2.0"),
        ModelInfo("bge-small", "BAAI/bge-small-en-v1.5", 384, 67, "MIT", query_prefix=BGE_QUERY),
        ModelInfo("arctic-s", "snowflake/snowflake-arctic-embed-s", 384, 130, "Apache-2.0",
                  query_prefix=BGE_QUERY),
        ModelInfo("bge-base", "BAAI/bge-base-en-v1.5", 768, 210, "MIT", query_prefix=BGE_QUERY),
        ModelInfo("nomic-q", "nomic-ai/nomic-embed-text-v1.5-Q", 768, 130, "Apache-2.0",
                  query_prefix="search_query: ", doc_prefix="search_document: "),
    ]
}


class Embedder(Protocol):
    key: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    def __init__(self, key: str, cache_dir: Path = Path("models")):
        if key not in MODELS:
            raise ConfigError(f"unknown embedder {key!r}; choose one of: {', '.join(MODELS)}")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from fastembed import TextEmbedding  # imported late: tests never load a model

        self.info = MODELS[key]
        self.key, self.dim = key, self.info.dim
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name=self.info.hf_name, cache_dir=str(cache_dir / "fastembed"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        docs = [self.info.doc_prefix + t for t in texts]
        return [v.tolist() for v in self._model.embed(docs, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([self.info.query_prefix + text]))).tolist()


def document_text(chunk: dict) -> str:
    """What gets embedded: citation and title give the vector the context of the article."""
    return f"{chunk['citation']}: {chunk['title']}\n{chunk['text']}"

"""Chunks and their vectors in Qdrant: one collection per embedding model.

Each chunk has two vectors: a dense one (meaning) and a sparse BM25 one (keywords).
Search modes: "dense", "bm25", or "hybrid" (both, merged by Qdrant with reciprocal rank fusion).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from . import bm25
from .embed import Embedder, document_text
from .errors import CollectionMissing, ConfigError, MissingDataError

MODES = ("dense", "bm25", "hybrid")
SCHEMA = "v2"  # bump when the vector layout changes, so old collections are not misread


def load_chunks(data_dir: Path) -> list[dict]:
    files = sorted((data_dir / "processed").glob("*.jsonl"))
    if not files:
        raise MissingDataError(f"no chunks in {data_dir / 'processed'}; run 'aicheck parse' first")
    chunks = []
    for f in files:
        with f.open(encoding="utf-8") as fh:
            chunks.extend(json.loads(line) for line in fh if line.strip())
    return chunks


def connect(url: str) -> QdrantClient:
    return QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(url=url)


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "ai-act-gdpr-check/" + chunk_id))


@dataclass
class Hit:
    chunk: dict
    score: float


class Store:
    def __init__(self, client: QdrantClient, embedder: Embedder):
        self.client, self.embedder = client, embedder
        self.collection = f"chunks_{SCHEMA}_{embedder.key}".replace("-", "_")

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def count(self) -> int:
        return self.client.count(self.collection).count if self.exists() else 0

    def index(self, chunks: list[dict], batch: int = 64) -> int:
        """(Re)build the collection from scratch, so a re-parse never leaves stale chunks."""
        if self.exists():
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": qm.VectorParams(size=self.embedder.dim, distance=qm.Distance.COSINE)},
            sparse_vectors_config={"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )
        texts = [document_text(c) for c in chunks]
        sparse = bm25.document_vectors(texts)  # over all chunks: BM25 needs the average length
        for start in range(0, len(chunks), batch):
            part = slice(start, start + batch)
            dense = self.embedder.embed_documents(texts[part])
            self.client.upsert(self.collection, points=[
                qm.PointStruct(id=point_id(c["id"]), payload=c, vector={
                    "dense": d, "bm25": qm.SparseVector(indices=sv[0], values=sv[1])})
                for c, d, sv in zip(chunks[part], dense, sparse[part])
            ])
        return self.count()

    def get(self, chunk_id: str) -> dict | None:
        """One chunk by its exact id (no search): used for citations the rules already know."""
        if not self.exists():
            raise CollectionMissing(f"collection {self.collection} not found; run 'aicheck index' first")
        points = self.client.retrieve(self.collection, ids=[point_id(chunk_id)], with_payload=True)
        return points[0].payload if points else None

    def search(self, question: str, k: int, mode: str = "hybrid", candidates: int = 20,
               where: dict | None = None) -> list[Hit]:
        """where: exact payload matches, e.g. {"kind": "annex", "number": "III"} to search one annex."""
        if mode not in MODES:
            raise ConfigError(f"unknown search mode {mode!r}; choose one of: {', '.join(MODES)}")
        if not self.exists():
            raise CollectionMissing(f"collection {self.collection} not found; run 'aicheck index' first")
        ids, vals = bm25.query_vector(question)
        sparse = qm.SparseVector(indices=ids, values=vals)
        flt = qm.Filter(must=[qm.FieldCondition(key=key, match=qm.MatchValue(value=value))
                              for key, value in where.items()]) if where else None
        if mode == "bm25":
            res = self.client.query_points(self.collection, query=sparse, using="bm25", limit=k,
                                           with_payload=True, query_filter=flt)
        elif mode == "dense":
            res = self.client.query_points(self.collection, query=self.embedder.embed_query(question),
                                           using="dense", limit=k, with_payload=True, query_filter=flt)
        else:
            n = max(candidates, k)
            res = self.client.query_points(
                self.collection, limit=k, with_payload=True, query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                prefetch=[qm.Prefetch(query=self.embedder.embed_query(question), using="dense", limit=n, filter=flt),
                          qm.Prefetch(query=sparse, using="bm25", limit=n, filter=flt)])
        return [Hit(p.payload, p.score) for p in res.points]

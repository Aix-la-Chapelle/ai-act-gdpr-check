"""Measure retrieval: does the right article come back for questions with known answers?"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from typing import Protocol

from .store import Hit


class Searcher(Protocol):
    def search(self, question: str, k: int) -> list[Hit]: ...


def matches(chunk_id: str, expected: str) -> bool:
    """ai_act:art5:p1 matches itself and its parts (ai_act:art5:p1:3), not ai_act:art5:p10."""
    return chunk_id == expected or chunk_id.startswith(expected + ":")


def first_rank(ids: list[str], expected: list[str]) -> int | None:
    for rank, cid in enumerate(ids, start=1):
        if any(matches(cid, e) for e in expected):
            return rank
    return None


@dataclass
class Report:
    k: int
    depth: int = 20
    rows: list[dict] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.rows)

    def hit_at(self, k: int) -> float:
        return sum(1 for r in self.rows if r["rank"] and r["rank"] <= k) / self.n

    @property
    def mrr(self) -> float:
        """Mean reciprocal rank within the top k."""
        return sum(1 / r["rank"] for r in self.rows if r["rank"] and r["rank"] <= self.k) / self.n

    @property
    def mean_seconds(self) -> float:
        return sum(r["seconds"] for r in self.rows) / self.n

    def summary(self) -> dict:
        return {"questions": self.n, "k": self.k, "hit@1": round(self.hit_at(1), 3),
                f"hit@{self.k}": round(self.hit_at(self.k), 3),
                f"hit@{self.depth}": round(self.hit_at(self.depth), 3), "mrr": round(self.mrr, 3),
                "mean_query_seconds": round(self.mean_seconds, 3)}


def load_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def evaluate(searcher: Searcher, questions: list[dict], k: int, depth: int = 20) -> Report:
    """Retrieve `depth` results per question; hit@k is what the model would see,
    hit@depth shows whether a reranker could still find the right chunk."""
    report = Report(k, max(depth, k))
    for q in questions:
        t0 = time.perf_counter()
        hits = searcher.search(q["question"], report.depth)
        seconds = time.perf_counter() - t0
        ids = [h.chunk["id"] for h in hits]
        report.rows.append({"id": q["id"], "question": q["question"], "expected": q["expected"],
                            "rank": first_rank(ids, q["expected"]), "returned": ids[:k],
                            "top_score": round(hits[0].score, 4) if hits else None,
                            "seconds": seconds})
    return report

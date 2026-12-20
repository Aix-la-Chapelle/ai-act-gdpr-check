"""Measure the agent on invented use cases with known answers.

Three numbers, because they fail for different reasons:
- rules: given the correct facts, is the risk class right? (should always be 10 of 10)
- trusting the model: its suggestions are used as they are and only unknown facts are asked;
  shows what happens without a person checking the model (it skips questions when wrong).
- confirming (the default): a person confirms or corrects every fact the rules use; counts how
  many corrections that took. The person here answers from the case's correct facts.
The model reads each description once; both modes reuse that reading.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from langgraph.types import Command

from .agent import build, run_to_pause
from .facts import Facts
from .rules import assess


def load_cases(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def rules_only(cases: list[dict]) -> list[dict]:
    return [{"id": c["id"], "expected": c["expected"], "got": assess(Facts(**c["facts"])).risk_class}
            for c in cases]


def cached(extractor):
    """Read each description once; remember the facts and the time it took."""
    memo: dict[str, tuple] = {}

    def extract(text):
        if text not in memo:
            t0 = time.perf_counter()
            memo[text] = (extractor(text), time.perf_counter() - t0)
        return memo[text][0]
    extract.memo = memo
    return extract


def end_to_end(cases: list[dict], extractor, store, confirm: bool = True, area_check: bool = False,
               label: str = "") -> list[dict]:
    rows = []
    extractor = extractor if hasattr(extractor, "memo") else cached(extractor)
    for case in cases:
        graph = build(extractor, store, confirm=confirm, area_check=area_check)
        thread = f"eval-{case['id']}-{label or ('confirm' if confirm else 'trust')}"
        t0 = time.perf_counter()
        step = run_to_pause(graph, thread, {"description": case["description"]})
        asked: list[str] = []
        corrections: list[str] = []
        while "pause" in step:
            pause = step["pause"]
            if "questions" in pause:
                resume = {}
                for q in pause["questions"]:
                    truth = case["facts"].get(q["fact"], "unknown")
                    asked.append(q["fact"])
                    if q.get("suggested") is not None:
                        if q["suggested"] == truth:
                            resume[q["fact"]] = ""  # accept the suggestion
                        else:
                            resume[q["fact"]] = truth
                            corrections.append(q["fact"])
                    else:
                        resume[q["fact"]] = truth
            else:
                resume = {"approved": True, "note": "evaluation run"}
            result = graph.invoke(Command(resume=resume), {"configurable": {"thread_id": thread}})
            pending = result.get("__interrupt__")
            step = {"pause": pending[0].value} if pending else {"done": result}
        state = step["done"]
        _, seconds = extractor.memo[case["description"]]
        filled = {n: v for n, v in state["suggested"].items() if n != "summary"}
        wrong = sorted(n for n, v in filled.items() if v != "unknown" and v != case["facts"].get(n, "unknown"))
        right = sorted(n for n, v in filled.items() if v != "unknown" and v == case["facts"].get(n, "unknown"))
        rows.append({"id": case["id"], "expected": case["expected"], "got": state["assessment"]["risk_class"],
                     "questions": len(asked), "corrections": corrections, "facts_right": len(right),
                     "facts_wrong": wrong, "facts_wrong_unasked": [n for n in wrong if n not in asked],
                     "extract_seconds": round(seconds, 1),
                     "total_seconds": round(time.perf_counter() - t0, 1)})
    return rows

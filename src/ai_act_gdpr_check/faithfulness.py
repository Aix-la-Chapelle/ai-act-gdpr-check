"""Does each cited source support its statement? A check per sentence of an answer.

The citation check in answer.py only confirms that an answer cites sources it was given. A model can still
cite the right-looking source for a wrong statement, the wrong source for a right one, or change a date or an
amount. This module checks every sentence of an answer against the sources it cites:

1. Figures (code, no model): every date, amount, percentage, number and Article or Annex reference in the
   sentence must appear in a cited source. A changed date or fine is the most expensive mistake in a legal
   draft and the easiest to check exactly.
2. Support (a scorer reads the sentence and each source together): the best cited source must reach a
   minimum score, and no source that was given but not cited may fit clearly better (a likely wrong number).

The result is a flag for the reviewer, not a verdict: a statement can pass and still be wrong, for example
when it contradicts its source in the same words. See the README for what the evaluation showed.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Protocol

from .bm25 import tokens

# (minimum support, margin) per scorer, chosen on eval/faithfulness_cases.json (see the README). Coverage is a
# share from 0 to 1; the cross-encoders give raw scores (roughly -11 to +11), so their values differ.
THRESHOLDS = {"coverage": (0.6, 0.2), "minilm-l6": (0.0, 2.0), "minilm-l12": (0.0, 2.0), "jina-tiny": (0.0, 0.2)}

SUPPORTED = "supported"
NO_CITATION = "no citation"
FIGURE_MISSING = "figure not in the cited source"
BETTER_SOURCE = "another source fits better"
WEAK = "weak support"


class Scorer(Protocol):
    """The same interface as the rerankers in rerank.py: higher means the text fits the query better."""
    key: str

    def scores(self, question: str, texts: list[str]) -> list[float]: ...


class CoverageScorer:
    """Share of the sentence's content words (stemmed) that occur in the source. Needs no model; a baseline."""
    key = "coverage"

    def scores(self, question: str, texts: list[str]) -> list[float]:
        words = set(tokens(question))
        if not words:
            return [0.0] * len(texts)
        return [len(words & set(tokens(t))) / len(words) for t in texts]


@dataclass
class StatementCheck:
    text: str
    cited: list[int]
    verdict: str
    missing_figures: list[str] = field(default_factory=list)
    support: float | None = None  # best score among the cited sources
    better_source: int | None = None  # 1-based number of an uncited source that fits clearly better
    better_score: float | None = None

    @property
    def flagged(self) -> bool:
        return self.verdict != SUPPORTED

    def to_dict(self) -> dict:
        return {**asdict(self), "flagged": self.flagged}


# ---- statements ----

_CITE = re.compile(r"\[(\d+)\]")
_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"‘'])|\n+")


def split_statements(answer: str) -> list[tuple[str, list[int]]]:
    """Sentences with the source numbers they cite. A citation after the full stop belongs to that sentence."""
    out: list[tuple[str, list[int]]] = []
    for part in _SENT_END.split(answer.strip()):
        part = part.strip()
        if not part:
            continue
        nums = [int(n) for n in _CITE.findall(part)]
        text = re.sub(r"\s+", " ", _CITE.sub("", part)).strip()
        text = re.sub(r"\s+([.,;:!?])", r"\1", text)
        if not re.search(r"[A-Za-z0-9]", text):  # only citations, e.g. "[2]." on its own: attach to previous
            if out:
                out[-1] = (out[-1][0], sorted(set(out[-1][1] + nums)))
            continue
        out.append((text, sorted(set(nums))))
    return out


# ---- figures ----

_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_WORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "ninety": "90"})
_DATE = re.compile(rf"\b(\d{{1,2}}) ({_MONTHS}) (\d{{4}})\b")
_REF = re.compile(r"\b(article|annex) (\d+[a-z]?|[ivx]+)((?:\(\w+\))*)")
_NUMBER = re.compile(r"\d+(?:[ ,.]\d{3})*(?:\.\d+)?%?")


def _normalise(text: str) -> str:
    t = text.lower().replace("\u00a0", " ").replace("\u202f", " ")
    t = re.sub(r"\b(" + "|".join(_WORDS) + r")\b", lambda m: _WORDS[m.group(1)], t)
    t = re.sub(r"(\d)\s*%", r"\1%", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*million\b",
               lambda m: str(int(round(float(m.group(1).replace(",", ".")) * 1_000_000))), t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*billion\b",
               lambda m: str(int(round(float(m.group(1).replace(",", ".")) * 1_000_000_000))), t)
    return re.sub(r"\s+", " ", t)


def _numbers(text: str) -> set[str]:
    return {re.sub(r"[ ,]", "", n) if re.fullmatch(r"\d+(?:[ ,]\d{3})+", n) else n.rstrip(".")
            for n in _NUMBER.findall(text)}


def figures(text: str) -> list[str]:
    """Dates, Article/Annex references and other numbers in a sentence, normalised (in order, unique)."""
    t = _normalise(text)
    found: list[str] = []
    for m in _DATE.finditer(t):
        found.append(f"{int(m.group(1))} {m.group(2)} {m.group(3)}")
    rest = _DATE.sub(" ", t)
    for m in _REF.finditer(rest):
        found.append(f"{m.group(1)} {m.group(2)}{m.group(3)}")
    rest = _REF.sub(" ", rest)
    rest = re.sub(r"\(\w{1,4}\)", " ", rest)  # point labels such as (a) or (ba) are not figures
    found += sorted(_numbers(rest), key=rest.find)
    return list(dict.fromkeys(found))


def missing_figures(statement: str, sources: list[str]) -> list[str]:
    """Figures of the statement that appear in none of the given source texts (citation lines included)."""
    hay = _normalise(" \n ".join(sources))
    hay_numbers = _numbers(_DATE.sub(" ", hay))
    missing = []
    for f in figures(statement):
        if re.fullmatch(rf"\d{{1,2}} (?:{_MONTHS}) \d{{4}}", f):
            ok = re.search(rf"\b0?{re.escape(f)}\b", hay) is not None
        elif f.startswith(("article ", "annex ")):
            # "Article 26" is supported by a source that is or names Article 26(7); "Article 26(7)" needs (7)
            ok = re.search(re.escape(f) + r"(?![0-9a-z])", hay) is not None
        else:
            ok = f in hay_numbers
        if not ok:
            missing.append(f)
    return missing


# ---- the check ----

def check_answer(answer: str, sources: list[str], scorer: Scorer | None = None,
                 min_support: float | None = None, margin: float | None = None) -> list[StatementCheck]:
    """Check every sentence of an answer. sources[i] is the text of source [i+1] as the model saw it,
    including its citation line, so that a reference such as "Article 26(7)" can be matched.
    Thresholds default to the values for the scorer (THRESHOLDS)."""
    if scorer is not None:
        default = THRESHOLDS.get(scorer.key, (0.0, 2.0))
        min_support = default[0] if min_support is None else min_support
        margin = default[1] if margin is None else margin
    out: list[StatementCheck] = []
    for text, cited in split_statements(answer):
        valid = [n for n in cited if 1 <= n <= len(sources)]
        if not valid:
            out.append(StatementCheck(text, cited, NO_CITATION))
            continue
        cited_texts = [sources[n - 1] for n in valid]
        check = StatementCheck(text, valid, SUPPORTED, missing_figures(text, cited_texts))
        if scorer is not None:
            scores = scorer.scores(text, sources)
            check.support = max(scores[n - 1] for n in valid)
            others = [(i + 1, s) for i, s in enumerate(scores) if i + 1 not in valid]
            if others:
                best = max(others, key=lambda p: p[1])
                if best[1] - check.support >= margin:
                    check.better_source, check.better_score = best
        if check.missing_figures:
            check.verdict = FIGURE_MISSING
        elif check.better_source is not None:
            check.verdict = BETTER_SOURCE
        elif check.support is not None and check.support < min_support:
            check.verdict = WEAK
        out.append(check)
    return out


def summary(checks: list[StatementCheck]) -> str:
    flagged = [c for c in checks if c.flagged]
    if not flagged:
        return f"Support check: all {len(checks)} statements fit their cited sources."
    lines = [f"Support check: {len(flagged)} of {len(checks)} statements need a closer look:"]
    for c in flagged:
        detail = c.verdict
        if c.missing_figures:
            detail += f" ({', '.join(c.missing_figures)})"
        if c.better_source is not None:
            detail += f" ([{c.better_source}] fits better than {c.cited})"
        lines.append(f"  - {detail}: \"{c.text[:110]}{'...' if len(c.text) > 110 else ''}\"")
    return "\n".join(lines)


# ---- evaluation on eval/faithfulness_cases.json ----

KINDS = ("supported", "changed_figure", "wrong_source", "unsupported_claim")


def evaluate(cases: list[dict], chunks: dict[str, dict], scorer: Scorer | None = None,
             min_support: float | None = None, margin: float | None = None) -> list[dict]:
    """One row per case: was it flagged, why, and the scores (so thresholds can be swept without re-scoring)."""
    from .embed import document_text

    rows = []
    for case in cases:
        missing = [cid for cid in case["sources"] if cid not in chunks]
        if missing:
            raise KeyError(f"case {case['id']}: chunk(s) not in the index: {', '.join(missing)}")
        texts = [document_text(chunks[cid]) for cid in case["sources"]]
        checks = check_answer(case["answer"], texts, scorer, min_support, margin)
        all_scores = scorer.scores(split_statements(case["answer"])[0][0], texts) if scorer else None
        rows.append({"id": case["id"], "kind": case["kind"], "label": case["label"],
                     "flagged": any(c.flagged for c in checks), "verdicts": [c.verdict for c in checks],
                     "missing_figures": [f for c in checks for f in c.missing_figures],
                     "cited": checks[0].cited if checks else [], "scores": all_scores})
    return rows


def rescore(rows: list[dict], min_support: float, margin: float) -> list[bool]:
    """Flags for other thresholds, from the stored scores; figure and citation flags do not depend on them."""
    return [bool(r["missing_figures"]) or NO_CITATION in r["verdicts"]
            or (r["scores"] is not None and _score_flag(r, min_support, margin)) for r in rows]


def _score_flag(r: dict, min_support: float, margin: float) -> bool:
    cited = max(r["scores"][n - 1] for n in r["cited"])
    others = [s for i, s in enumerate(r["scores"]) if i + 1 not in r["cited"]]
    return cited < min_support or (bool(others) and max(others) - cited >= margin)


def make_scorer(key: str, make_reranker=None) -> Scorer | None:
    """'coverage' (no model), 'off' (figures only), or a reranker key from rerank.py."""
    if key == "off":
        return None
    if key == "coverage":
        return CoverageScorer()
    if make_reranker is None:
        from .rerank import CrossEncoderReranker as make_reranker
    return make_reranker(key)


def tally(rows: list[dict], flags: list[bool] | None = None) -> dict:
    """Per kind: how many cases were flagged. For 'supported' a flag is a false alarm."""
    flags = flags if flags is not None else [r["flagged"] for r in rows]
    out = {}
    for kind in KINDS:
        idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
        out[kind] = (sum(flags[i] for i in idx), len(idx))
    return out

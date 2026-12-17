"""Grounded extraction: a fact from the model counts only if the model can show where it came from.

Three checks, all in code:
1. Evidence: every value comes with a quote from the description, and the quote must appear
   in the description word for word. No valid quote: the fact stays "unknown".
2. Asymmetry: a wrong "no" is dangerous (it skips a check), a wrong "yes" only adds work.
   So a "no" needs a negative quote ("does not ...", "no data ..."), and "area: none" is never
   accepted from the model: an unknown area is asked or decided by search.
3. Area by search: the description is searched against the eight Annex III points. The model's
   area is accepted only when the search agrees.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .facts import ANNEX_III, Facts

NEGATION = re.compile(r"\b(no|not|never|without|none|nor|neither|only|cannot)\b|n't\b", re.IGNORECASE)
POINT_TO_AREA = {f"ai_act:annexIII:p{n}": area for area, n in ANNEX_III.items()}


@dataclass
class Extraction:
    facts: Facts
    evidence: dict = field(default_factory=dict)  # fact -> quote that was verified
    rejected: dict = field(default_factory=dict)  # fact -> why the model's value was not used
    area_search: str = ""  # the Annex III area the search found, if any


def schema() -> dict:
    """JSON schema for the model: each fact as {value, evidence}."""
    props: dict = {"summary": {"type": "string"}}
    for name, info in Facts.model_fields.items():
        if name == "summary":
            continue
        allowed = list(getattr(info.annotation, "__args__", ()))
        props[name] = {"type": "object", "description": info.description or "",
                       "properties": {"value": {"type": "string", "enum": allowed},
                                      "evidence": {"type": "string"}},
                       "required": ["value", "evidence"]}
    return {"type": "object", "properties": props, "required": list(props)}


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[\"'“”‘’`]", "", text).lower().split()).strip(" .,;:")


def quote_found(quote: str, description: str) -> bool:
    q = _norm(quote)
    return len(q) >= 8 and q in _norm(description)


def ground(raw: dict, description: str) -> Extraction:
    """Keep only values the model backed with a real quote; negative values need a negative quote."""
    data, evidence, rejected = {"summary": str(raw.get("summary", ""))[:300]}, {}, {}
    for name in Facts.model_fields:
        if name == "summary":
            continue
        item = raw.get(name) or {}
        value = str(item.get("value", "unknown")) if isinstance(item, dict) else "unknown"
        quote = str(item.get("evidence", "")) if isinstance(item, dict) else ""
        allowed = getattr(Facts.model_fields[name].annotation, "__args__", ())
        if value not in allowed or value == "unknown":
            continue
        if name == "area" and value == "none":
            rejected[name] = "'none' is never taken from the model"
            continue
        if not quote_found(quote, description):
            rejected[name] = "no matching quote in the description"
            continue
        if value == "no" and not NEGATION.search(quote):
            rejected[name] = "a 'no' needs a negative quote"
            continue
        data[name], evidence[name] = value, quote.strip()
    return Extraction(Facts(**data), evidence, rejected)


def area_by_search(store, description: str) -> str:
    """The Annex III area whose text best matches the description (hybrid search on Annex III only)."""
    hits = store.search(description, 1, "hybrid", candidates=8, where={"kind": "annex", "number": "III"})
    if not hits:
        return ""
    base = ":".join(hits[0].chunk["id"].split(":")[:3])
    return POINT_TO_AREA.get(base, "")


def cross_check_area(ex: Extraction, search_area: str) -> Extraction:
    """Accept the model's area only if the search found the same one."""
    ex.area_search = search_area
    if ex.facts.area != "unknown" and ex.facts.area != search_area:
        ex.rejected["area"] = f"model said {ex.facts.area}, search found {search_area or 'nothing'}"
        ex.evidence.pop("area", None)
        ex.facts = ex.facts.model_copy(update={"area": "unknown"})
    return ex

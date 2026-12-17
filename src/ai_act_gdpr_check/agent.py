"""The use-case check as a LangGraph workflow.

    extract (model fills the facts form)
      -> check (which facts are still unknown?) -> ask (pause for the person) -> check ...
      -> draft (rules + exact citations, no model) -> review (pause for the reviewer) -> done

Pauses use LangGraph interrupts with a checkpointer, so an assessment can wait for answers
and resume exactly where it stopped. The model only extracts facts; the risk class comes
from code (rules.py), and every citation is looked up by its exact id in the index.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Callable, TypedDict

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import __version__
from .facts import PROHIBITED_FIELDS, QUESTIONS, Facts, relevant, valid_answer
from .grounding import Extraction, area_by_search, cross_check_area, ground, schema
from .rules import Assessment, Ref, assess

MAX_ROUNDS = 3
TEXT_BASIS = ("Based on Regulation (EU) 2024/1689 as originally published and Regulation (EU) 2016/679. "
              "The AI Act was amended by Regulation (EU) 2026/1744 (Digital Omnibus on AI), which changes "
              "application dates and adds prohibited practices; those amendments are not in this index yet.")
OUT_OF_SCOPE = ("Not checked: AI in products covered by Annex I (Article 6(1)), general-purpose AI models, "
                "other prohibited practices of Article 5(1) not asked about, application dates, national law.")

EXTRACT_SYSTEM = """You fill in a form about an AI use case for a legal reviewer.
Answer each field only from the description. Use "yes" or "no" only when the description clearly says so;
otherwise use "unknown". Never guess. For area, use "none" only when the description clearly fits none of the
listed areas, otherwise "unknown". Reply with JSON matching the schema."""


class State(TypedDict, total=False):
    description: str
    facts: dict
    suggested: dict  # what the model's facts were before anyone answered
    evidence: dict
    rejected: dict
    area_search: str
    source: dict  # fact name -> "description" or "person"
    rounds: int
    asked: list
    assessment: dict
    citations: list
    report: str
    review: dict
    model: str


Extractor = Callable[[str], "Facts | Extraction"]


def ollama_extractor(ollama_url: str, model: str, client: httpx.Client | None = None) -> Extractor:
    """Fill the facts form with a local model, using Ollama's structured output (a JSON schema)."""
    http = client or httpx.Client(timeout=600)

    def extract(description: str) -> Facts:
        resp = http.post(f"{ollama_url}/api/chat", json={
            "model": model, "stream": False, "options": {"temperature": 0},
            "format": Facts.model_json_schema(),
            "messages": [{"role": "system", "content": EXTRACT_SYSTEM},
                         {"role": "user", "content": description}],
        })
        resp.raise_for_status()
        try:
            return Facts.model_validate_json(resp.json()["message"]["content"])
        except ValueError:
            return Facts()  # unusable answer: everything stays unknown and is asked
    return extract


GROUNDED_SYSTEM = """You fill in a form about an AI use case for a legal reviewer.
For every field give a value and, as evidence, the exact sentence or phrase from the description that
supports it, copied word for word. If the description does not say it, use "unknown" with empty evidence.
A "no" needs a phrase from the description that says no. Never guess. Reply with JSON matching the schema."""


def grounded_extractor(ollama_url: str, model: str, client: httpx.Client | None = None) -> Extractor:
    """Ask the model for each fact plus a quote; keep only facts whose quote checks out (grounding.py)."""
    http = client or httpx.Client(timeout=600)

    def extract(description: str) -> Extraction:
        resp = http.post(f"{ollama_url}/api/chat", json={
            "model": model, "stream": False, "options": {"temperature": 0}, "format": schema(),
            "messages": [{"role": "system", "content": GROUNDED_SYSTEM},
                         {"role": "user", "content": description}],
        })
        resp.raise_for_status()
        try:
            raw = json.loads(resp.json()["message"]["content"])
        except (ValueError, KeyError, TypeError):
            return Extraction(Facts())
        return ground(raw if isinstance(raw, dict) else {}, description)
    return extract


def resolve(store, ref: Ref) -> dict:
    """The exact chunk (or part) behind a reference, narrowed to a point such as (f)."""
    candidates = [ref.chunk] + [f"{ref.chunk}:{n}" for n in range(2, 12)]
    for cid in candidates:
        chunk = store.get(cid)
        if chunk is None:
            if cid == ref.chunk:
                break
            continue
        if ref.quote_from:
            at = chunk["text"].find(ref.quote_from)
            if at < 0:
                continue  # in a later part
            start = max(chunk["text"].rfind("\n", 0, at), chunk["text"].rfind(". ", 0, at) + 1) + 1
            return {"id": cid, "citation": chunk["citation"], "title": chunk["title"],
                    "excerpt": chunk["text"][start:start + 400].strip(), "url": chunk["url"], "found": True}
        if not ref.point:
            return {"id": cid, "citation": chunk["citation"], "title": chunk["title"],
                    "excerpt": chunk["text"][:400], "url": chunk["url"], "found": True}
        m = re.search(r"(^|\n)" + re.escape(ref.point) + r" ", chunk["text"])
        if m:
            start = m.start() + (1 if chunk["text"][m.start()] == "\n" else 0)
            return {"id": cid, "citation": chunk["citation"] + ref.point, "title": chunk["title"],
                    "excerpt": chunk["text"][start:start + 400], "url": chunk["url"], "found": True}
    return {"id": ref.chunk, "citation": f"{ref.chunk} {ref.point}".strip(), "title": "", "excerpt": "",
            "url": "", "found": False}


def decisive(facts: Facts, name: str) -> bool:
    """A "yes" to a prohibited practice decides the whole result on its own, so a person always confirms it."""
    return name in PROHIBITED_FIELDS and getattr(facts, name) == "yes"


def to_ask(facts: Facts, source: dict, confirm: bool) -> list[str]:
    """Facts the rules depend on that are unknown, or only suggested by the model when confirming or decisive."""
    return [n for n in relevant(facts)
            if getattr(facts, n) == "unknown"
            or (source.get(n) == "model" and (confirm or decisive(facts, n)))]


def build(extractor: Extractor, store, checkpointer=None, confirm: bool = True, area_check: bool = False):
    """confirm=True: every model suggestion the rules use is confirmed by a person (the default).
    confirm=False trusts the model's suggestions (to measure how often that goes wrong, or with grounding).
    area_check=True: the model's area is kept only if a search of Annex III finds the same area."""
    def extract(state: State) -> State:
        result = extractor(state["description"])
        ex = result if isinstance(result, Extraction) else Extraction(result)
        if area_check:
            ex = cross_check_area(ex, area_by_search(store, state["description"]))
        facts = ex.facts
        source = {n: "model" for n in Facts.model_fields
                  if n != "summary" and getattr(facts, n) != "unknown"}
        return {"facts": facts.model_dump(), "suggested": facts.model_dump(), "source": source, "rounds": 0,
                "asked": [], "evidence": ex.evidence, "rejected": ex.rejected, "area_search": ex.area_search}

    def check(state: State) -> State:
        return {}

    def route(state: State) -> str:
        missing = to_ask(Facts(**state["facts"]), state["source"], confirm)
        return "ask" if missing and state["rounds"] < MAX_ROUNDS else "draft"

    def ask(state: State) -> State:
        facts = Facts(**state["facts"])
        missing = to_ask(facts, state["source"], confirm)
        answers = interrupt({"questions": [
            {"fact": n, "question": QUESTIONS[n],
             "suggested": getattr(facts, n) if state["source"].get(n) == "model" else None,
             "evidence": (state.get("evidence") or {}).get(n, ""),
             "hint": (f"search of Annex III points to: {state['area_search']}"
                      if n == "area" and state.get("area_search") else "")}
            for n in missing]})
        data, source = facts.model_dump(), dict(state["source"])
        for name in missing:
            raw = (answers or {}).get(name)
            value = str(raw).strip().lower() if raw is not None else ""
            if value == "" and source.get(name) == "model":
                source[name] = "model, confirmed"  # the person accepted the suggestion
            elif valid_answer(name, value) and value != "unknown":
                corrected = source.get(name) == "model" and value != data[name]
                data[name] = value
                source[name] = "model, corrected" if corrected else ("model, confirmed" if source.get(name) == "model" else "person")
            elif source.get(name) == "model":
                data[name], source[name] = "unknown", "person: unknown"
        if not to_ask(Facts(**data), source, confirm) or all(data[n] == "unknown" for n in missing):
            # nothing new: stop asking instead of looping
            return {"facts": data, "source": source, "rounds": MAX_ROUNDS, "asked": state["asked"] + missing}
        return {"facts": data, "source": source, "rounds": state["rounds"] + 1, "asked": state["asked"] + missing}

    def draft(state: State) -> State:
        result = assess(Facts(**state["facts"]))
        refs = list(dict.fromkeys(r for f in result.findings for r in f.refs))
        cites = [resolve(store, r) for r in refs]
        return {"assessment": _assessment_dict(result), "citations": cites,
                "report": render(state["description"], Facts(**state["facts"]), state["source"], result,
                                 refs, cites, state.get("evidence") or {}, state.get("area_search", ""))}

    def review(state: State) -> State:
        decision = interrupt({"report": state["report"]})
        approved = bool((decision or {}).get("approved"))
        return {"review": {"approved": approved, "note": str((decision or {}).get("note", ""))[:2000],
                           "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}}

    g = StateGraph(State)
    for name, fn in (("extract", extract), ("check", check), ("ask", ask), ("draft", draft), ("review", review)):
        g.add_node(name, fn)
    g.add_edge(START, "extract")
    g.add_edge("extract", "check")
    g.add_conditional_edges("check", route, {"ask": "ask", "draft": "draft"})
    g.add_edge("ask", "check")
    g.add_edge("draft", "review")
    g.add_edge("review", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def _assessment_dict(a: Assessment) -> dict:
    return {"risk_class": a.risk_class, "open_facts": a.open_facts,
            "findings": [{"step": f.step, "text": f.text, "refs": [asdict(r) for r in f.refs]} for f in a.findings]}


def render(description: str, facts: Facts, source: dict, a: Assessment, refs: list[Ref],
           cites: list[dict], evidence: dict | None = None, area_search: str = "") -> str:
    number = {ref: i for i, ref in enumerate(refs, start=1)}
    evidence = evidence or {}
    lines = ["# AI use-case check (DRAFT for human review, not legal advice)", "",
             f"**Use case:** {description.strip()}", "", f"**Proposed risk class (AI Act): {a.risk_class}**", ""]
    lines += ["## Facts used", "", "| Fact | Value | From | Evidence quoted by the model |", "|---|---|---|---|"]
    for name in Facts.model_fields:
        if name != "summary":
            quote = evidence.get(name, "").replace("|", "/")[:90]
            lines.append(f"| {name} | {getattr(facts, name)} | {source.get(name, '-')} | {quote} |")
    if area_search:
        lines += ["", f"A search of the Annex III points matched the description to: **{area_search}**."]
    current = None
    for f in a.findings:
        if f.step != current:
            lines += ["", f"## {f.step}", ""]
            current = f.step
        marks = " ".join(f"[{number[r]}]" for r in f.refs)
        lines.append(f"- {f.text} {marks}".rstrip())
    if a.open_facts:
        lines += ["", "## Open questions", "", "Still unknown, so the result may change:", ""]
        lines += [f"- {QUESTIONS.get(n, n)}" for n in a.open_facts]
    lines += ["", "## Sources", ""]
    for i, c in enumerate(cites, start=1):
        if c["found"]:
            excerpt = " ".join(c["excerpt"].split())[:300]
            lines.append(f"{i}. **{c['citation']}** ({c['title']}): \"{excerpt}…\" [EUR-Lex]({c['url']})")
        else:
            lines.append(f"{i}. **{c['citation']}**: NOT FOUND in the index. Check the source by hand.")
    lines += ["", "## Scope", "", f"- {TEXT_BASIS}", f"- {OUT_OF_SCOPE}",
              f"- Generated by ai-act-gdpr-check {__version__}. The risk class comes from fixed rules. The model only "
              "suggested facts from the description; the 'From' column shows which facts a person confirmed, "
              "corrected or supplied."]
    return "\n".join(lines) + "\n"


def to_json(state: dict) -> str:
    keep = {k: state.get(k) for k in ("description", "facts", "suggested", "source", "evidence", "rejected",
                                       "area_search", "asked", "assessment", "citations", "review", "model")}
    keep["version"] = __version__
    keep["text_basis"] = TEXT_BASIS
    return json.dumps(keep, indent=2, ensure_ascii=False)


def run_to_pause(graph, thread: str, payload: Any) -> dict:
    """Run until the next pause or the end; returns {"pause": ...} or {"done": state}."""
    config = {"configurable": {"thread_id": thread}}
    result = graph.invoke(payload, config)
    pending = result.get("__interrupt__") if isinstance(result, dict) else None
    if pending:
        return {"pause": pending[0].value}
    return {"done": graph.get_state(config).values}

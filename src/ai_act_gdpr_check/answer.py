"""Answer a question from retrieved chunks only, with citations, using a local Ollama model."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import time

import httpx

from .store import Hit

REFUSAL = "NO SOURCE FOUND"

SYSTEM = f"""You answer questions about the EU AI Act and the GDPR.
Use ONLY the numbered sources you are given. Do not use any other knowledge.
After every statement, cite the source number in square brackets, for example [1] or [2][3].
If the sources do not answer the question, reply with exactly: {REFUSAL}
Answer in at most 150 words, in plain English. This is a draft for a human reviewer, not legal advice."""


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] {h.chunk['citation']}: {h.chunk['title']}\n{h.chunk['text']}"
              for i, h in enumerate(hits, start=1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


@dataclass
class Answer:
    text: str
    hits: list[Hit]
    cited: list[int]
    invalid: list[int]
    refused: bool
    stats: dict
    support: list = field(default_factory=list)  # faithfulness.StatementCheck per sentence

    @property
    def support_flagged(self) -> int:
        return sum(1 for c in self.support if c.flagged)

    @property
    def citations_ok(self) -> bool:
        """The answer cites at least one source and only sources it was given (or is a clean refusal).

        Whether each cited source supports its statement is checked separately (faithfulness.py, `support`)."""
        return self.refused or (bool(self.cited) and not self.invalid)


def is_refusal(text: str) -> bool:
    """Only the exact refusal counts; a partial answer that also says it is a refusal is not one."""
    return text.strip().rstrip(".").strip() == REFUSAL


def check_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    nums = sorted({int(x) for x in re.findall(r"\[(\d+)\]", text)})
    return [x for x in nums if 1 <= x <= n_sources], [x for x in nums if not 1 <= x <= n_sources]


def ask_with(question: str, hits: list[Hit], chat, scorer=None) -> Answer:
    """Answer from the numbered sources with any chat model (llm.py); nothing is sent without sources.

    Every sentence is then checked against its cited sources (faithfulness.py): figures always, support
    too when a scorer (a reranker) is given."""
    if not hits:
        return Answer(REFUSAL, [], [], [], True, {})
    t0 = time.perf_counter()
    reply = chat.chat(SYSTEM, build_prompt(question, hits))
    text = reply.text.strip()
    refused = is_refusal(text)
    cited, invalid = check_citations(text, len(hits))
    stats = {"total_seconds": round(time.perf_counter() - t0, 1), **reply.stats}
    support = []
    if not refused:
        from .embed import document_text
        from .faithfulness import check_answer

        support = check_answer(text, [document_text(h.chunk) for h in hits], scorer)
    return Answer(text, hits, cited, invalid, refused, stats, support)


def ask(question: str, hits: list[Hit], ollama_url: str, model: str,
        client: httpx.Client | None = None, timeout: float = 600) -> Answer:
    """The local model through Ollama (kept for the API and the tests)."""
    from .llm import OllamaChat

    own = client is None
    client = client or httpx.Client(timeout=timeout)
    try:
        return ask_with(question, hits, OllamaChat(ollama_url, model, client))
    finally:
        if own:
            client.close()

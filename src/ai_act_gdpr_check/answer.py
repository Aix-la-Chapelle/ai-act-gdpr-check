"""Answer a question from retrieved chunks only, with citations, using a local Ollama model."""

from __future__ import annotations

import re
from dataclasses import dataclass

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

    @property
    def citations_ok(self) -> bool:
        """The answer cites at least one source and only sources it was given (or is a clean refusal).

        This does NOT check that each cited source supports the statement (faithfulness)."""
        return self.refused or (bool(self.cited) and not self.invalid)


def is_refusal(text: str) -> bool:
    """Only the exact refusal counts; a partial answer that also says it is a refusal is not one."""
    return text.strip().rstrip(".").strip() == REFUSAL


def check_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    nums = sorted({int(x) for x in re.findall(r"\[(\d+)\]", text)})
    return [x for x in nums if 1 <= x <= n_sources], [x for x in nums if not 1 <= x <= n_sources]


def ask(question: str, hits: list[Hit], ollama_url: str, model: str,
        client: httpx.Client | None = None, timeout: float = 600) -> Answer:
    if not hits:
        return Answer(REFUSAL, [], [], [], True, {})
    own = client is None
    client = client or httpx.Client(timeout=timeout)
    try:
        resp = client.post(f"{ollama_url}/api/chat", json={
            "model": model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": build_prompt(question, hits)}],
        })
        resp.raise_for_status()
        data = resp.json()
    finally:
        if own:
            client.close()
    text = data["message"]["content"].strip()
    refused = is_refusal(text)
    cited, invalid = check_citations(text, len(hits))
    ns = 1e9
    stats = {
        "prompt_tokens": data.get("prompt_eval_count"),
        "prompt_seconds": round(data.get("prompt_eval_duration", 0) / ns, 1),
        "answer_tokens": data.get("eval_count"),
        "answer_seconds": round(data.get("eval_duration", 0) / ns, 1),
        "total_seconds": round(data.get("total_duration", 0) / ns, 1),
    }
    return Answer(text, hits, cited, invalid, refused, stats)

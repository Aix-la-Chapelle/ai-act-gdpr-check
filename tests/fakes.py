"""A tiny deterministic embedder for tests: word counts hashed into a fixed-size vector."""

import hashlib
import math
import re


class FakeEmbedder:
    key, dim = "fake", 256

    def _vec(self, text):
        v = [0.0] * self.dim
        for w in re.findall(r"[a-z]+", text.lower()):
            if len(w) > 3:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def chunk(cid, text, title="Title", citation=None):
    return {"id": cid, "law": cid.split(":")[0], "title": title, "text": text,
            "citation": citation or f"Act, {cid}", "url": "https://eur-lex.europa.eu/x"}


CHUNKS = [
    chunk("ai_act:art5:p1", "The following AI practices shall be prohibited: emotion recognition in the workplace."),
    chunk("ai_act:art50:p1", "Providers shall ensure that people are informed that they are interacting with an AI system chatbot."),
    chunk("gdpr:art33:p1", "A personal data breach shall be notified to the supervisory authority within 72 hours."),
    chunk("gdpr:art17:p1", "The data subject shall have the right to obtain erasure of personal data."),
]


class FakeReranker:
    """Scores by shared words, so tests can see the order change."""

    key = "fake-rr"

    def scores(self, question, texts):
        q = set(re.findall(r"[a-z]+", question.lower()))
        return [float(len(q & set(re.findall(r"[a-z]+", t.lower())))) for t in texts]

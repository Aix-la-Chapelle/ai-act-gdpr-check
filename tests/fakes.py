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


def law_chunks():
    """Small stand-ins for every chunk the rules cite, with the same ids and structure as the real ones."""
    def c(cid, text, title="T"):
        law, rest = cid.split(":", 1)
        name = "AI Act" if law == "ai_act" else "GDPR"
        return chunk(cid, text, title, citation=f"{name}, {rest}")
    out = [
        c("ai_act:art5:p1", "1. The following AI practices shall be prohibited:\n(a) manipulative techniques;\n"
          "(b) exploiting vulnerabilities;"),
        c("ai_act:art5:p1:2", "(ba) generating intimate material of an identifiable person without consent;\n"
          "(bb) generating child sexual abuse material;\n(c) social scoring of natural persons;\n"
          "(d) predictive policing;\n(e) untargeted scraping of facial images;"),
        c("ai_act:art5:p1:3", "(f) inferring emotions of a natural person in the areas of workplace and "
          "education institutions;\n(g) biometric categorisation;\n(h) real-time remote biometric identification;"),
        c("ai_act:art5:p1a", "1a. The prohibitions in points (ba) and (bb) apply to providers where that is the "
          "intended purpose or a reasonably foreseeable output, and to deployers that use the system for it."),
        c("ai_act:art113", "This Regulation shall apply from 2 August 2026.\nHowever:\n(c) Chapter III, Sections 1, "
          "2 and 3 shall apply from 2 December 2027 as regards Annex III."),
        c("ai_act:art6:p3", "3. By derogation from paragraph 2, an AI system referred to in Annex III shall not be "
          "considered to be high-risk where it does not pose a significant risk.\nNotwithstanding the first "
          "subparagraph, an AI system shall always be considered to be high-risk where the AI system performs "
          "profiling of natural persons."),
        c("ai_act:art6:p4", "4. A provider who considers that an AI system is not high-risk shall document its "
          "assessment."),
        c("ai_act:art16", "Providers of high-risk AI systems shall: (a) ensure compliance;"),
        c("ai_act:art26:p1", "1. Deployers of high-risk AI systems shall use them in accordance with instructions."),
        c("ai_act:art4:p1", "1. Providers and deployers of AI systems shall take measures to support AI literacy."),
        c("gdpr:art6:p1", "1. Processing shall be lawful only if at least one of the following applies:"),
        c("gdpr:art9:p1", "1. Processing of special categories of personal data shall be prohibited."),
        c("gdpr:art22:p1", "1. The data subject shall have the right not to be subject to a decision based solely "
          "on automated processing."),
        c("gdpr:art35:p1", "1. The controller shall carry out a data protection impact assessment."),
        c("gdpr:art35:p3", "3. A data protection impact assessment shall in particular be required in the case of:"),
    ]
    annex = {
        1: "Biometrics: remote biometric identification systems, emotion recognition systems.",
        2: "Critical infrastructure: safety components in road traffic, water, gas, heating and electricity.",
        3: "Education and vocational training: admission, evaluate learning outcomes, steer the learning process.",
        4: "Employment: recruitment or selection of natural persons, analyse and filter job applications, "
           "evaluate candidates, decisions on promotion and termination.",
        5: "Essential private and public services: evaluate the creditworthiness of natural persons, "
           "credit score, risk assessment and pricing in life and health insurance.",
        6: "Law enforcement: polygraphs, reliability of evidence.",
        7: "Migration, asylum and border control management.",
        8: "Administration of justice and democratic processes.",
    }
    for n, text in annex.items():
        item = c(f"ai_act:annexIII:p{n}", f"{n}. {text}")
        item.update(kind="annex", number="III")
        out.append(item)
    out += [c(f"ai_act:art50:p{n}", f"{n}. Transparency paragraph {n}.") for n in range(1, 5)]
    return out

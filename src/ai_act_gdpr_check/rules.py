"""The legal checks as code: deterministic, testable, every finding tied to exact articles.

The model never decides the risk class. It only extracts facts; these rules apply the
AI Act (consolidated text of 27 July 2026, as amended by Regulation (EU) 2026/1744) and
GDPR to them in a fixed order: prohibited practices (Article 5), high-risk
use cases (Article 6(2) and Annex III, then the Article 6(3) exception and its profiling
rule), transparency (Article 50), then GDPR. Annex I (AI in regulated products) and
general-purpose AI models are out of scope and listed as such in every report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .facts import ANNEX_III, GENERATIVE_PROHIBITED_FIELDS, PROHIBITED_FIELDS, Facts, needed


@dataclass(frozen=True)
class Ref:
    chunk: str  # base chunk id, e.g. "ai_act:art5:p1"
    point: str = ""  # e.g. "(f)": the citation is narrowed to that point
    quote_from: str = ""  # start the quoted excerpt at the sentence containing these words


@dataclass
class Finding:
    step: str
    text: str
    refs: list[Ref] = field(default_factory=list)


@dataclass
class Assessment:
    risk_class: str
    findings: list[Finding]
    open_facts: list[str]


PROHIBITED: dict[str, tuple[str, str]] = {
    "manipulation_or_exploiting_vulnerabilities": (
        "Manipulative techniques or exploiting vulnerabilities to distort behaviour are prohibited.", "(a)"),
    "social_scoring": ("Social scoring that leads to unfavourable treatment is prohibited.", "(c)"),
    "emotion_recognition_at_work_or_school": (
        "Inferring emotions of people at the workplace or in education is prohibited, except for medical or "
        "safety reasons.", "(f)"),
    "realtime_biometric_id_for_law_enforcement": (
        "Real-time remote biometric identification in public spaces for law enforcement is prohibited, "
        "with narrow exceptions.", "(h)"),
    "nonconsensual_intimate_content": (
        "Generating or manipulating realistic intimate or sexually explicit material of an identifiable person "
        "without their explicit consent is prohibited (since 2 December 2026). For a provider this applies when it "
        "is the intended purpose, or when such output is reasonably foreseeable without adequate safeguards; for a "
        "deployer, when the system is used for it.", "(ba)"),
    "child_sexual_abuse_material": (
        "Generating or manipulating child sexual abuse material is prohibited (since 2 December 2026). For a "
        "provider this applies when it is the intended purpose, or when such output is reasonably foreseeable "
        "without adequate safeguards; for a deployer, when the system is used for it.", "(bb)"),
}

CLASSES = ("prohibited", "high-risk", "not high-risk (Article 6(3) exception)", "transparency obligations",
           "minimal", "undetermined")


def assess(f: Facts) -> Assessment:
    findings: list[Finding] = []
    # the newer prohibitions only concern systems that generate or manipulate content
    if f.generates_synthetic_content == "no":
        checked = list(PROHIBITED_FIELDS)
    else:
        checked = [*PROHIBITED_FIELDS, *GENERATIVE_PROHIBITED_FIELDS]
    unknown = [n for n in checked if getattr(f, n) == "unknown"]
    if f.generates_synthetic_content == "unknown":
        unknown.append("generates_synthetic_content")

    # 1. Prohibited practices
    hits = [n for n in checked if getattr(f, n) == "yes"]
    for n in hits:
        text, point = PROHIBITED[n]
        refs = [Ref("ai_act:art5:p1", point)]
        if n in GENERATIVE_PROHIBITED_FIELDS:
            refs.append(Ref("ai_act:art5:p1a"))  # when the prohibition applies to providers and deployers
        findings.append(Finding("Prohibited practices", text, refs))
    if hits:
        risk = "prohibited"
    elif unknown:
        risk = "undetermined"
    else:
        risk = ""

    # 2. High-risk use cases
    if not risk:
        if f.area == "unknown":
            risk = "undetermined"
        elif f.area in ANNEX_III:
            annex = Ref(f"ai_act:annexIII:p{ANNEX_III[f.area]}")
            if f.profiling == "yes":
                risk = "high-risk"
                findings.append(Finding("High-risk", f"The use case is listed in Annex III ({f.area}), and the "
                                        "system profiles people, so it is always high-risk.",
                                        [annex, Ref("ai_act:art6:p3", quote_from="performs profiling")]))
            elif f.profiling == "no" and f.only_narrow_or_preparatory_task == "yes":
                risk = "not high-risk (Article 6(3) exception)"
                findings.append(Finding("High-risk", f"The use case is listed in Annex III ({f.area}), but the "
                                        "system only performs a narrow procedural or preparatory task and does "
                                        "not profile people, so the exception can apply. The provider must "
                                        "document this assessment.",
                                        [annex, Ref("ai_act:art6:p3"), Ref("ai_act:art6:p4")]))
            elif f.profiling == "no" and f.only_narrow_or_preparatory_task == "no":
                risk = "high-risk"
                findings.append(Finding("High-risk", f"The use case is listed in Annex III ({f.area}), and none "
                                        "of the Article 6(3) exceptions applies.", [annex, Ref("ai_act:art6:p3")]))
            else:
                risk = "undetermined"
        else:
            findings.append(Finding("High-risk", "The use case is not in an Annex III area.", []))

    # 3. Transparency (applies alongside any class except prohibited)
    transparency = []
    if risk != "prohibited":
        if f.interacts_with_people == "yes":
            transparency.append(Finding("Transparency", "People must be informed that they are interacting with "
                                        "an AI system, unless that is obvious (provider obligation).",
                                        [Ref("ai_act:art50:p1")]))
        if f.generates_synthetic_content == "yes":
            if f.role == "provider":
                transparency.append(Finding("Transparency", "Generated content must be marked in a "
                                            "machine-readable format as artificially generated (provider "
                                            "obligation).", [Ref("ai_act:art50:p2")]))
            else:
                transparency.append(Finding("Transparency", "As a deployer: if the system creates deep fakes, "
                                            "disclose that the content is artificially generated.",
                                            [Ref("ai_act:art50:p4")]))
    findings += transparency
    if not risk:
        risk = "transparency obligations" if transparency and any(
            r.chunk in ("ai_act:art50:p1", "ai_act:art50:p2") for t in transparency for r in t.refs) else "minimal"

    # 4. Obligations
    if risk == "high-risk":
        findings.append(Finding("Obligations", "The requirements for high-risk AI systems in Annex III apply from "
                                "2 December 2027.", [Ref("ai_act:art113", "(c)")]))
        if f.role == "provider":
            findings.append(Finding("Obligations", "Provider obligations for high-risk AI systems apply.",
                                    [Ref("ai_act:art16")]))
        elif f.role == "deployer":
            findings.append(Finding("Obligations", "Deployer obligations apply, including use according to the "
                                    "instructions and human oversight.", [Ref("ai_act:art26:p1")]))
    if risk != "prohibited" and f.role in ("provider", "deployer"):
        findings.append(Finding("Obligations", "Take measures to support the AI literacy of staff who operate or "
                                "use the system.", [Ref("ai_act:art4:p1")]))

    # 5. GDPR
    if f.personal_data == "yes":
        findings.append(Finding("GDPR", "Processing personal data needs a legal basis.", [Ref("gdpr:art6:p1")]))
        if f.special_category_data == "yes":
            findings.append(Finding("GDPR", "Special categories of personal data may only be processed under an "
                                    "exception in Article 9(2).", [Ref("gdpr:art9:p1")]))
        if f.solely_automated_decision_with_legal_effect == "yes":
            findings.append(Finding("GDPR", "People have the right not to be subject to a decision based solely "
                                    "on automated processing with legal or similarly significant effects, "
                                    "unless an exception applies.", [Ref("gdpr:art22:p1")]))
        if f.profiling == "yes" or f.special_category_data == "yes" or risk == "high-risk":
            findings.append(Finding("GDPR", "A data protection impact assessment is likely required; check the "
                                    "cases in Article 35(3).", [Ref("gdpr:art35:p1"), Ref("gdpr:art35:p3")]))
    elif f.personal_data == "no":
        findings.append(Finding("GDPR", "According to the facts given, no personal data is processed.", []))

    return Assessment(risk, findings, needed(f))

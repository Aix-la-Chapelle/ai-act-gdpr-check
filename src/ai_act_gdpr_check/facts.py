"""The facts about a use case that the rules need: filled by the model, confirmed by a person.

Every fact is "yes", "no" or "unknown". The model may only answer "yes" or "no" when the
description says so; everything else stays "unknown" and becomes a follow-up question.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Tri = Literal["yes", "no", "unknown"]

# Annex III areas of the AI Act and their point numbers
ANNEX_III: dict[str, int] = {
    "biometrics": 1,
    "critical_infrastructure": 2,
    "education": 3,
    "employment": 4,
    "essential_services": 5,
    "law_enforcement": 6,
    "migration": 7,
    "justice_democracy": 8,
}
Area = Literal["none", "biometrics", "critical_infrastructure", "education", "employment",
               "essential_services", "law_enforcement", "migration", "justice_democracy", "unknown"]

PROHIBITED_FIELDS = ("emotion_recognition_at_work_or_school", "social_scoring",
                     "manipulation_or_exploiting_vulnerabilities", "realtime_biometric_id_for_law_enforcement")
# Prohibitions added by Regulation (EU) 2026/1744 (Article 5(1)(ba) and (bb)); they concern systems that
# generate or manipulate content, so they are only asked when the system does that
GENERATIVE_PROHIBITED_FIELDS = ("nonconsensual_intimate_content", "child_sexual_abuse_material")


class Facts(BaseModel):
    summary: str = Field(default="", description="One sentence: what the AI system does and for whom.")
    role: Literal["provider", "deployer", "unknown"] = Field(
        default="unknown", description="provider = the organisation develops the AI system; "
        "deployer = it uses a system developed by someone else.")
    area: Area = Field(
        default="unknown", description="The area the system is used in: biometrics, critical_infrastructure, "
        "education (admission, grading, exams), employment (recruiting, promotion, task allocation, monitoring "
        "workers), essential_services (credit scoring, insurance pricing, public benefits, emergency calls), "
        "law_enforcement, migration, justice_democracy; none if it is none of these.")
    emotion_recognition_at_work_or_school: Tri = Field(
        default="unknown", description="Does it infer emotions of people at the workplace or in education?")
    social_scoring: Tri = Field(
        default="unknown", description="Does it score people by social behaviour or personal traits, leading "
        "to unfavourable treatment in unrelated contexts?")
    manipulation_or_exploiting_vulnerabilities: Tri = Field(
        default="unknown", description="Does it use subliminal or manipulative techniques, or exploit "
        "vulnerabilities due to age, disability or social situation, to distort behaviour?")
    realtime_biometric_id_for_law_enforcement: Tri = Field(
        default="unknown", description="Is it real-time remote biometric identification in public spaces "
        "for law enforcement?")
    nonconsensual_intimate_content: Tri = Field(
        default="unknown", description="Is the system meant to generate or manipulate realistic intimate or "
        "sexually explicit images, video or audio of an identifiable real person without that person's explicit "
        "consent, or can it readily do so without adequate safeguards?")
    child_sexual_abuse_material: Tri = Field(
        default="unknown", description="Is the system meant to generate or manipulate child sexual abuse "
        "material, or can it readily do so without adequate safeguards?")
    profiling: Tri = Field(
        default="unknown", description="Does it evaluate personal aspects of people (performance, reliability, "
        "behaviour, economic situation, health, preferences)?")
    only_narrow_or_preparatory_task: Tri = Field(
        default="unknown", description="Does it only perform a narrow procedural or preparatory task "
        "(for example extracting or formatting data) without assessing or ranking people?")
    interacts_with_people: Tri = Field(
        default="unknown", description="Do people interact with it directly, for example by chatting?")
    generates_synthetic_content: Tri = Field(
        default="unknown", description="Does it generate text, images, audio or video?")
    personal_data: Tri = Field(default="unknown", description="Does it process personal data?")
    special_category_data: Tri = Field(
        default="unknown", description="Does it process health data, biometric data for identification, or "
        "data revealing racial or ethnic origin, political opinions, religion, trade union membership, sex "
        "life or sexual orientation?")
    solely_automated_decision_with_legal_effect: Tri = Field(
        default="unknown", description="Does it decide about people without meaningful human involvement, "
        "with legal or similarly significant effects (for example rejecting a loan or an applicant)?")


QUESTIONS: dict[str, str] = {
    "role": "Will your organisation develop this AI system itself (provider), or use a system developed by "
            "someone else (deployer)?",
    "area": "Which area is it used in? biometrics, critical_infrastructure, education, employment, "
            "essential_services (credit, insurance, public benefits), law_enforcement, migration, "
            "justice_democracy, or none?",
    "emotion_recognition_at_work_or_school": "Does the system infer the emotions of people at work or in "
                                             "education (for example from faces or voices)?",
    "social_scoring": "Does the system score people by their social behaviour or personal traits, with "
                      "consequences in unrelated situations?",
    "manipulation_or_exploiting_vulnerabilities": "Does the system use manipulative or subliminal techniques, or "
                                                  "target people's vulnerabilities (age, disability, social "
                                                  "situation)?",
    "realtime_biometric_id_for_law_enforcement": "Is it real-time remote biometric identification in public "
                                                 "spaces for law enforcement?",
    "nonconsensual_intimate_content": "Is the system meant to generate or manipulate realistic intimate or "
                                      "sexually explicit images, video or audio of an identifiable real person "
                                      "without that person's explicit consent, or could it readily do so without "
                                      "adequate safeguards?",
    "child_sexual_abuse_material": "Is the system meant to generate or manipulate child sexual abuse material, or "
                                   "could it readily do so without adequate safeguards?",
    "profiling": "Does the system evaluate personal aspects of people, such as their performance, reliability, "
                 "behaviour or economic situation?",
    "only_narrow_or_preparatory_task": "Does the system only do a narrow procedural or preparatory task (for "
                                       "example extracting or formatting data), without assessing, scoring or "
                                       "ranking people?",
    "interacts_with_people": "Do people interact with the system directly, for example by chatting with it?",
    "generates_synthetic_content": "Does the system generate text, images, audio or video?",
    "personal_data": "Does the system process personal data?",
    "special_category_data": "Does it process special categories of personal data (health, biometric "
                             "identification, ethnic origin, political opinions, religion, trade union "
                             "membership, sex life or sexual orientation)?",
    "solely_automated_decision_with_legal_effect": "Does the system make decisions about people without "
                                                   "meaningful human involvement, with legal or similarly "
                                                   "significant effects?",
}


def relevant(f: Facts) -> list[str]:
    """The facts the rules depend on for this use case, in the order a reviewer would ask them."""
    want = ["role", *PROHIBITED_FIELDS, "generates_synthetic_content"]
    if f.generates_synthetic_content == "yes":
        want += GENERATIVE_PROHIBITED_FIELDS
    want.append("area")
    if f.area in ANNEX_III:
        want.append("profiling")
        if f.profiling == "no":
            want.append("only_narrow_or_preparatory_task")
    want += ["interacts_with_people", "personal_data"]
    if f.personal_data == "yes":
        want += ["special_category_data", "solely_automated_decision_with_legal_effect"]
    return want


def needed(f: Facts) -> list[str]:
    """Facts the rules depend on that are still unknown."""
    return [name for name in relevant(f) if getattr(f, name) == "unknown"]


def valid_answer(field: str, value: str) -> bool:
    allowed = Facts.model_fields[field].annotation
    return value in getattr(allowed, "__args__", ())

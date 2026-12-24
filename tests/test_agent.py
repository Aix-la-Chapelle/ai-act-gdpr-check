import json
from pathlib import Path

import httpx
import pytest
from langgraph.types import Command

from ai_act_gdpr_check.agent import build, ollama_extractor, resolve, run_to_pause, to_json
from ai_act_gdpr_check.assess_eval import end_to_end, load_cases, rules_only
from ai_act_gdpr_check.facts import PROHIBITED_FIELDS, Facts, needed
from ai_act_gdpr_check.rules import Ref, assess
from ai_act_gdpr_check.store import Store, connect

from fakes import FakeEmbedder, law_chunks

CASES = load_cases(Path(__file__).parents[1] / "eval" / "use_cases.json")
NONE_PROHIBITED = {n: "no" for n in PROHIBITED_FIELDS}


@pytest.fixture(scope="module")
def store():
    s = Store(connect(":memory:"), FakeEmbedder())
    s.index(law_chunks())
    return s


def run(graph, thread, description, answers=None, review=None):
    """Drive the graph like a person would; returns (final state, list of question rounds).
    A suggestion that matches the person's answer is accepted with an empty answer (Enter)."""
    step = run_to_pause(graph, thread, {"description": description})
    rounds = []
    while "pause" in step:
        pause = step["pause"]
        if "questions" in pause:
            rounds.append([q["fact"] for q in pause["questions"]])
            resume = {}
            for q in pause["questions"]:
                value = (answers or {}).get(q["fact"], "unknown")
                resume[q["fact"]] = "" if q.get("suggested") == value else value
        else:
            resume = review or {"approved": True, "note": ""}
        result = graph.invoke(Command(resume=resume), {"configurable": {"thread_id": thread}})
        pending = result.get("__interrupt__")
        step = {"pause": pending[0].value} if pending else {"done": result}
    return step["done"], rounds


# ---- rules ----

def test_rules_get_every_labelled_case_right():
    assert [r["got"] for r in rules_only(CASES)] == [c["expected"] for c in CASES]


def test_all_risk_classes_are_covered_by_the_cases():
    assert {c["expected"] for c in CASES} == {"prohibited", "high-risk", "not high-risk (Article 6(3) exception)",
                                             "transparency obligations", "minimal"}


def test_unknown_prohibited_practice_means_undetermined_not_minimal():
    f = Facts(role="deployer", area="none", interacts_with_people="no", generates_synthetic_content="no")
    assert assess(f).risk_class == "undetermined"


def test_prohibited_wins_even_with_other_facts_unknown():
    a = assess(Facts(emotion_recognition_at_work_or_school="yes"))
    assert a.risk_class == "prohibited"
    assert a.findings[0].refs == [Ref("ai_act:art5:p1", "(f)")]


def test_profiling_overrides_the_exception():
    f = Facts(**NONE_PROHIBITED, generates_synthetic_content="no", area="employment", profiling="yes",
              only_narrow_or_preparatory_task="yes")
    assert assess(f).risk_class == "high-risk"


def test_questions_follow_the_rules():
    f = Facts(**NONE_PROHIBITED, role="deployer", area="employment", interacts_with_people="no",
              generates_synthetic_content="no", personal_data="no")
    assert needed(f) == ["profiling"]
    assert needed(f.model_copy(update={"profiling": "no"})) == ["only_narrow_or_preparatory_task"]
    assert needed(f.model_copy(update={"profiling": "yes"})) == []
    assert needed(f.model_copy(update={"personal_data": "yes", "profiling": "yes"})) == [
        "special_category_data", "solely_automated_decision_with_legal_effect"]


# ---- citations ----

def test_citations_are_narrowed_to_points_and_sentences(store):
    f = resolve(store, Ref("ai_act:art5:p1", "(f)"))
    assert f["found"] and f["id"] == "ai_act:art5:p1:3" and f["citation"].endswith("(f)")
    assert f["excerpt"].startswith("(f) inferring emotions")
    p = resolve(store, Ref("ai_act:art6:p3", quote_from="performs profiling"))
    assert p["excerpt"].startswith("Notwithstanding the first subparagraph")


def test_nonconsensual_intimate_content_is_prohibited_with_the_amended_refs(store):
    f = Facts(**NONE_PROHIBITED, role="provider", generates_synthetic_content="yes",
              nonconsensual_intimate_content="yes", child_sexual_abuse_material="no")
    a = assess(f)
    assert a.risk_class == "prohibited"
    refs = {(r.chunk, r.point) for x in a.findings for r in x.refs}
    assert ("ai_act:art5:p1", "(ba)") in refs and ("ai_act:art5:p1a", "") in refs
    assert all(resolve(store, Ref(cid, pt))["found"] for cid, pt in refs)


def test_unknown_generation_leaves_the_new_prohibitions_open():
    f = Facts(**NONE_PROHIBITED, role="deployer", area="none", interacts_with_people="no", personal_data="no")
    a = assess(f)
    assert a.risk_class == "undetermined" and "generates_synthetic_content" in a.open_facts


def test_high_risk_states_the_amended_application_date(store):
    f = Facts(**NONE_PROHIBITED, role="deployer", generates_synthetic_content="no", area="employment",
              profiling="yes", interacts_with_people="no", personal_data="no")
    a = assess(f)
    dated = [x for x in a.findings if "2 December 2027" in x.text]
    assert dated and dated[0].refs[0].chunk == "ai_act:art113"
    assert resolve(store, dated[0].refs[0])["found"]


def test_missing_citation_is_flagged_not_hidden(store):
    assert resolve(store, Ref("ai_act:art999")) ["found"] is False


# ---- the LangGraph workflow ----

def test_flow_confirms_suggestions_asks_unknowns_and_resumes(store):
    known = Facts(role="deployer", area="employment", personal_data="yes")
    graph = build(lambda d: known, store)
    gold = CASES[0]["facts"]
    state, rounds = run(graph, "t-flow", CASES[0]["description"], answers=gold)
    assert len(rounds) == 1
    assert {"role", "area", "profiling", "special_category_data"} <= set(rounds[0])  # suggestions are confirmed too
    assert state["assessment"]["risk_class"] == "high-risk"
    assert state["source"]["role"] == "model, confirmed" and state["source"]["profiling"] == "person"
    assert state["review"]["approved"] is True
    report = state["report"]
    assert "Proposed risk class (AI Act): high-risk" in report and "[1]" in report
    sources = report.split("## Sources")[1]
    assert "1. **AI Act, annexIII:p4**" in sources and "NOT FOUND" not in sources
    assert "Regulation (EU) 2026/1744" in report  # the text basis is always stated


def test_a_follow_up_round_happens_when_an_answer_opens_a_new_question(store):
    graph = build(lambda d: Facts(**NONE_PROHIBITED, role="deployer", area="employment",
                                  interacts_with_people="no", generates_synthetic_content="no",
                                  personal_data="no"), store, confirm=False)
    state, rounds = run(graph, "t-two", "x", answers={"profiling": "no", "only_narrow_or_preparatory_task": "yes"})
    assert rounds == [["profiling"], ["only_narrow_or_preparatory_task"]]
    assert state["assessment"]["risk_class"] == "not high-risk (Article 6(3) exception)"


def test_unanswered_questions_stop_and_stay_open(store):
    graph = build(lambda d: Facts(), store)
    state, rounds = run(graph, "t-none", "x", answers={})
    assert len(rounds) == 1  # no loop when nothing new is learned
    assert state["assessment"]["risk_class"] == "undetermined"
    assert "## Open questions" in state["report"]


def test_invalid_answers_are_ignored(store):
    graph = build(lambda d: Facts(), store)
    state, _ = run(graph, "t-bad", "x", answers={"role": "owner", "area": "space", "social_scoring": "maybe"})
    assert state["facts"]["role"] == "unknown" and state["facts"]["social_scoring"] == "unknown"


def test_rejection_is_recorded(store):
    graph = build(lambda d: Facts(**CASES[7]["facts"]), store, confirm=False)
    state, rounds = run(graph, "t-rej", "x", review={"approved": False, "note": "needs legal"})
    assert rounds == [] and state["review"] == {"approved": False, "note": "needs legal", "at": state["review"]["at"]}
    assert json.loads(to_json(state))["review"]["approved"] is False


def perfect(d):
    return Facts(**next(c["facts"] for c in CASES if c["description"] == d))


def test_end_to_end_with_perfect_extraction(store):
    trusted = end_to_end(CASES, perfect, store, confirm=False)
    assert all(r["got"] == r["expected"] and r["facts_wrong"] == [] for r in trusted)
    # only a "yes" to a prohibited practice is asked when trusting: one question per prohibited case
    assert all(r["questions"] == (1 if r["expected"] == "prohibited" else 0) for r in trusted)
    confirmed = end_to_end(CASES, perfect, store, confirm=True)
    assert all(r["got"] == r["expected"] and r["questions"] > 0 and r["corrections"] == [] for r in confirmed)


def test_confirming_catches_what_trusting_the_model_gets_wrong(store):
    # the mistakes the 3B model actually made on the CV case: area "none", interacts "yes"
    case = CASES[0]
    wrong = Facts(**{**case["facts"], "area": "none", "interacts_with_people": "yes"})
    trusted = end_to_end([case], lambda d: wrong, store, confirm=False)[0]
    confirmed = end_to_end([case], lambda d: wrong, store, confirm=True)[0]
    assert trusted["got"] == "transparency obligations" and trusted["questions"] == 0  # silently wrong
    assert confirmed["got"] == "high-risk"
    assert sorted(confirmed["corrections"]) == ["area", "interacts_with_people"]
    assert trusted["facts_wrong"] == ["area", "interacts_with_people"]


def test_corrected_and_unknown_answers_are_recorded(store):
    graph = build(lambda d: Facts(role="provider", area="none"), store)
    state, _ = run(graph, "t-src", "x", answers={"role": "deployer", "area": "unknown"})
    assert state["source"]["role"] == "model, corrected" and state["facts"]["role"] == "deployer"
    assert state["facts"]["area"] == "unknown" and state["source"]["area"] == "person: unknown"


# ---- the extraction call ----

def test_extractor_uses_the_schema_and_temperature_zero():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": json.dumps({"role": "deployer", "area": "employment"})}})

    f = ollama_extractor("http://127.0.0.1:11434", "m", httpx.Client(transport=httpx.MockTransport(handler)))("x")
    assert (f.role, f.area, f.profiling) == ("deployer", "employment", "unknown")
    assert seen["format"]["properties"]["area"] and seen["options"]["temperature"] == 0


def test_unusable_model_output_leaves_everything_unknown():
    def handler(req):
        return httpx.Response(200, json={"message": {"content": '{"role": "boss"}'}})

    f = ollama_extractor("http://127.0.0.1:11434", "m", httpx.Client(transport=httpx.MockTransport(handler)))("x")
    assert f == Facts()


# ---- grounding ----

from ai_act_gdpr_check.grounding import Extraction, cross_check_area, ground, quote_found, schema  # noqa: E402

DESC = ("Our HR department wants to buy a tool that reads incoming CVs, scores every applicant and ranks them. "
        "Recruiters make the final decision. It does not chat with anyone.")


def test_quotes_must_appear_word_for_word():
    assert quote_found("scores every applicant", DESC)
    assert quote_found("  “Scores every applicant.” ", DESC)  # quotes, case and punctuation are ignored
    assert not quote_found("ranks every candidate", DESC)  # paraphrase is not evidence
    assert not quote_found("CVs", DESC)  # too short to mean anything


def test_only_backed_values_survive():
    ex = ground({
        "role": {"value": "deployer", "evidence": "Our HR department wants to buy a tool"},
        "area": {"value": "none", "evidence": ""},
        "profiling": {"value": "yes", "evidence": "scores every applicant and ranks them"},
        "interacts_with_people": {"value": "yes", "evidence": "users talk to it"},
        "personal_data": {"value": "no", "evidence": "reads incoming CVs"},
        "solely_automated_decision_with_legal_effect": {"value": "no", "evidence": "Recruiters make the final decision"},
        "generates_synthetic_content": {"value": "no", "evidence": "It does not chat with anyone"},
        "social_scoring": {"value": "maybe", "evidence": "x"},
    }, DESC)
    f = ex.facts
    assert (f.role, f.profiling, f.generates_synthetic_content) == ("deployer", "yes", "no")
    assert f.area == f.interacts_with_people == f.personal_data == f.social_scoring == "unknown"
    assert f.solely_automated_decision_with_legal_effect == "unknown"  # a "no" without a negative quote
    assert set(ex.rejected) == {"area", "interacts_with_people", "personal_data",
                                "solely_automated_decision_with_legal_effect"}
    assert ex.evidence["profiling"] == "scores every applicant and ranks them"


def test_area_is_kept_only_when_the_search_agrees():
    agree = cross_check_area(Extraction(Facts(area="employment")), "employment")
    assert agree.facts.area == "employment" and "area" not in agree.rejected
    clash = cross_check_area(Extraction(Facts(area="education")), "employment")
    assert clash.facts.area == "unknown" and "search found employment" in clash.rejected["area"]


def test_schema_asks_for_value_and_evidence_per_fact():
    s = schema()
    assert s["properties"]["area"]["properties"]["value"]["enum"][-1] == "unknown"
    assert s["properties"]["profiling"]["required"] == ["value", "evidence"]


def test_grounded_extractor_end_to_end_with_a_mocked_model():
    from ai_act_gdpr_check.agent import grounded_extractor

    reply = {"summary": "CV ranking", "profiling": {"value": "yes", "evidence": "scores every applicant"},
             "area": {"value": "employment", "evidence": "invented sentence"}}

    def handler(req):
        body = json.loads(req.content)
        assert body["format"]["properties"]["profiling"]["properties"]["evidence"]
        return httpx.Response(200, json={"message": {"content": json.dumps(reply)}})

    ex = grounded_extractor("http://127.0.0.1:11434", "m",
                            httpx.Client(transport=httpx.MockTransport(handler)))(DESC)
    assert ex.facts.profiling == "yes" and ex.facts.area == "unknown"
    assert ex.rejected["area"] == "no matching quote in the description"


def test_report_shows_evidence_and_the_area_search(store):
    ex = Extraction(Facts(**{**CASES[0]["facts"]}), evidence={"profiling": "scores every applicant"})
    graph = build(lambda d: ex, store, confirm=False, area_check=True)
    state, _ = run(graph, "t-ev", CASES[0]["description"], answers=CASES[0]["facts"])
    assert "| profiling | yes | model | scores every applicant |" in state["report"]
    assert "A search of the Annex III points matched the description to:" in state["report"]


def test_area_search_finds_the_matching_annex_point(store):
    from ai_act_gdpr_check.grounding import area_by_search

    assert area_by_search(store, "We want to analyse and filter job applications and rank candidates.") == "employment"
    assert area_by_search(store, "A model that predicts the creditworthiness of consumers.") == "essential_services"


def test_a_prohibited_yes_is_always_asked_even_when_trusting():
    from ai_act_gdpr_check.agent import to_ask

    f = Facts(role="deployer", social_scoring="yes")
    assert "social_scoring" in to_ask(f, {"social_scoring": "model"}, confirm=False)
    assert "social_scoring" not in to_ask(f, {"social_scoring": "model, confirmed"}, confirm=False)
    assert "role" not in to_ask(f, {"role": "model"}, confirm=False)  # other trusted facts are not asked

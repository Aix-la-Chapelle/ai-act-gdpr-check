import json

import pytest

from ai_act_gdpr_check.embed import MODELS, FastEmbedder, document_text
from ai_act_gdpr_check.evaluate import Report, evaluate, first_rank, matches
from ai_act_gdpr_check.store import Store, connect, load_chunks, point_id

from fakes import CHUNKS, FakeEmbedder


@pytest.fixture
def store():
    s = Store(connect(":memory:"), FakeEmbedder())
    s.index(CHUNKS)
    return s


def test_index_and_search(store):
    assert store.count() == 4
    assert store.collection == "chunks_v2_fake"
    hits = store.search("how fast must a data breach be notified", 2)
    assert hits[0].chunk["id"] == "gdpr:art33:p1"
    assert hits[0].chunk["citation"] == "Act, gdpr:art33:p1"  # payload keeps the citation


def test_reindex_replaces_instead_of_adding(store):
    store.index(CHUNKS[:2])
    assert store.count() == 2


def test_search_without_index_explains_what_to_do():
    with pytest.raises(LookupError, match="aicheck index"):
        Store(connect(":memory:"), FakeEmbedder()).search("x", 3)


def test_point_ids_are_stable_uuids():
    assert point_id("gdpr:art9:p1") == point_id("gdpr:art9:p1") != point_id("gdpr:art9:p2")


def test_load_chunks(tmp_path):
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "gdpr.jsonl").write_text("\n".join(json.dumps(c) for c in CHUNKS) + "\n")
    assert [c["id"] for c in load_chunks(tmp_path)] == [c["id"] for c in CHUNKS]
    with pytest.raises(FileNotFoundError, match="aicheck parse"):
        load_chunks(tmp_path / "missing")


def test_expected_id_matches_parts_but_not_other_paragraphs():
    assert matches("ai_act:art5:p1", "ai_act:art5:p1")
    assert matches("ai_act:art5:p1:3", "ai_act:art5:p1")
    assert not matches("ai_act:art5:p10", "ai_act:art5:p1")
    assert not matches("ai_act:art50:p1", "ai_act:art5")
    assert first_rank(["a:1", "ai_act:art5:p1:2"], ["ai_act:art5:p1"]) == 2
    assert first_rank(["a:1"], ["b"]) is None


def test_report_metrics():
    rep = Report(4, rows=[{"rank": 1, "seconds": 0.1}, {"rank": 2, "seconds": 0.3},
                          {"rank": None, "seconds": 0.2}, {"rank": 4, "seconds": 0.2}])
    assert rep.hit_at(1) == 0.25
    assert rep.hit_at(4) == 0.75
    assert rep.mrr == pytest.approx((1 + 0.5 + 0.25) / 4)
    assert rep.mean_seconds == pytest.approx(0.2)


def test_evaluate_end_to_end(store):
    qs = [{"id": "q1", "question": "data breach notified to authority", "expected": ["gdpr:art33:p1"]},
          {"id": "q2", "question": "chatbot must inform people", "expected": ["ai_act:art50"]}]
    s = evaluate(store, qs, 2).summary()
    assert s["hit@1"] == 1.0 and s["mrr"] == 1.0 and s["questions"] == 2


def test_model_registry_follows_model_cards():
    assert MODELS["bge-small"].query_prefix.startswith("Represent this sentence")
    assert MODELS["bge-small"].doc_prefix == ""
    assert (MODELS["nomic-q"].query_prefix, MODELS["nomic-q"].doc_prefix) == ("search_query: ", "search_document: ")
    assert MODELS["minilm"].query_prefix == ""


def test_unknown_embedder_is_refused_before_any_download():
    with pytest.raises(ValueError, match="unknown embedder"):
        FastEmbedder("gpt-embed")


def test_document_text_includes_citation_and_title():
    assert document_text(CHUNKS[0]).startswith("Act, ai_act:art5:p1: Title\n")

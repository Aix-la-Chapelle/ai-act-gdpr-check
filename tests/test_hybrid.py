import pytest

from ai_act_gdpr_check import bm25
from ai_act_gdpr_check.rerank import RERANKERS, CrossEncoderReranker, rerank
from ai_act_gdpr_check.retrieve import Retriever
from ai_act_gdpr_check.store import Hit, Store, connect

from fakes import CHUNKS, FakeEmbedder, FakeReranker, chunk


@pytest.fixture
def store():
    s = Store(connect(":memory:"), FakeEmbedder())
    s.index(CHUNKS)
    return s


def test_tokens_are_stemmed_and_stop_words_dropped():
    assert bm25.tokens("The applicants shall be notified of the applications") == \
        ["applic", "notifi", "applic"]


def test_bm25_weights_saturate_and_ids_are_stable():
    (ids, vals), = bm25.document_vectors(["breach breach breach breach"])
    assert ids == [bm25.term_id("breach")] and 1.0 < vals[0] < bm25.K1 + 1
    assert bm25.query_vector("breach Breach") == ([bm25.term_id("breach")], [1.0])


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_every_mode_finds_the_obvious_chunk(store, mode):
    assert store.search("personal data breach notified within 72 hours", 2, mode)[0].chunk["id"] == "gdpr:art33:p1"


def test_bm25_needs_shared_words_but_hybrid_still_returns_k(store):
    assert store.search("zzz unknown words", 3, "bm25") == []
    assert len(store.search("zzz unknown words", 3, "hybrid")) == 3  # the dense side always answers


def test_unknown_mode_is_refused(store):
    with pytest.raises(ValueError, match="unknown search mode"):
        store.search("x", 3, "magic")


def test_rerank_reorders_and_cuts_to_k():
    hits = [Hit(CHUNKS[0], 0.9), Hit(CHUNKS[2], 0.1)]
    out = rerank(FakeReranker(), "data breach notified supervisory authority", hits, 1)
    assert [h.chunk["id"] for h in out] == ["gdpr:art33:p1"]
    assert rerank(FakeReranker(), "q", [], 3) == []


def test_retriever_strategies(store):
    r = Retriever(store, "hybrid+rerank", FakeReranker(), candidates=4)
    assert r.name == "hybrid+rerank:fake-rr"
    assert r.search("right to obtain erasure of personal data", 1)[0].chunk["id"] == "gdpr:art17:p1"
    assert Retriever(store, "bm25").search("erasure", 1)[0].chunk["id"] == "gdpr:art17:p1"
    with pytest.raises(ValueError, match="needs a reranker"):
        Retriever(store, "hybrid+rerank")
    with pytest.raises(ValueError, match="unknown strategy"):
        Retriever(store, "best")


def test_old_collections_are_not_reused():
    assert Store(connect(":memory:"), FakeEmbedder()).collection.startswith("chunks_v2_")


def test_unknown_reranker_is_refused_before_any_download():
    with pytest.raises(ValueError, match="unknown reranker"):
        CrossEncoderReranker("big-one")
    assert set(RERANKERS) == {"minilm-l6", "minilm-l12", "jina-tiny"}

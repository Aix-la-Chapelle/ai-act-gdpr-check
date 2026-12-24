import json

import httpx
import pytest
from fastapi.testclient import TestClient

from ai_act_gdpr_check.api import create_app, read_api_key
from ai_act_gdpr_check.config import Settings, check_service_url
from ai_act_gdpr_check.errors import ConfigError
from ai_act_gdpr_check.retrieve import Retriever
from ai_act_gdpr_check.service import Service
from ai_act_gdpr_check.store import Store, connect

from fakes import CHUNKS, FakeEmbedder

KEY = "k" * 32


def fake_ollama(reply="A breach must be notified within 72 hours [1].", status=200):
    def handler(req):
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})
        body = json.loads(req.content)
        assert "72 hours" in body["messages"][1]["content"]  # the retrieved source reached the model
        return httpx.Response(status, json={"message": {"content": reply}, "prompt_eval_count": 10,
                                            "prompt_eval_duration": 1e9, "eval_count": 5,
                                            "eval_duration": 1e9, "total_duration": 2e9})
    return httpx.Client(transport=httpx.MockTransport(handler))


def make_client(api_key=None, **ollama):
    def make():
        store = Store(connect(":memory:"), FakeEmbedder())
        store.index(CHUNKS)
        settings = Settings.from_env()
        return Service(settings, store, Retriever(store, "hybrid"), http=fake_ollama(**ollama))
    return TestClient(create_app(make, api_key))


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no .env from the developer's folder


def test_health():
    with make_client() as c:
        h = c.get("/health").json()
    assert h["ok"] and h["chunks"] == 4 and h["model_pulled"] and h["version"]


def test_search_returns_numbered_cited_sources():
    with make_client() as c:
        r = c.post("/search", json={"question": "data breach notified within 72 hours", "k": 2})
    assert r.status_code == 200
    s = r.json()["sources"]
    assert s[0]["number"] == 1 and s[0]["id"] == "gdpr:art33:p1" and s[0]["citation"] and s[0]["url"]


def test_ask_returns_answer_check_and_notice():
    with make_client() as c:
        r = c.post("/ask", json={"question": "How fast must a data breach be notified?"})
    body = r.json()
    assert r.status_code == 200 and body["citations_ok"] and body["cited"] == [1]
    assert body["notice"] == "Draft for human review, not legal advice."
    assert body["stats"]["total_seconds"] == 2.0


def test_ask_reports_a_failed_citation_check():
    with make_client(reply="Within 72 hours [9].") as c:
        body = c.post("/ask", json={"question": "How fast must a data breach be notified?"}).json()
    assert not body["citations_ok"] and body["invalid_citations"] == [9]


def test_ollama_errors_become_503_without_internals():
    with make_client(status=404) as c:
        r = c.post("/ask", json={"question": "How fast must a data breach be notified?"})
    assert r.status_code == 503 and "Ollama returned HTTP 404" in r.json()["detail"]


@pytest.mark.parametrize("payload", [{"question": "x"}, {"question": "valid question", "k": 50}, {}])
def test_input_is_validated(payload):
    with make_client() as c:
        assert c.post("/search", json=payload).status_code == 422


def test_api_key_is_enforced_except_for_health():
    with make_client(api_key=KEY) as c:
        q = {"question": "data breach notified"}
        assert c.post("/search", json=q).status_code == 401
        assert c.post("/search", json=q, headers={"X-API-Key": "wrong" * 5}).status_code == 401
        assert c.post("/search", json=q, headers={"X-API-Key": KEY}).status_code == 200
        assert c.get("/health").status_code == 200


def test_api_key_file(tmp_path):
    f = tmp_path / "api.key"
    f.write_text(KEY + "\n")
    assert read_api_key(str(f)) == KEY
    assert read_api_key(None) is None
    f.write_text("short")
    with pytest.raises(ConfigError, match="16 characters"):
        read_api_key(str(f))
    with pytest.raises(ConfigError, match="cannot be read"):
        read_api_key(str(tmp_path / "missing.key"))


def test_compose_service_names_only_when_allowed():
    with pytest.raises(ConfigError):
        check_service_url("http://ollama:11434", "OLLAMA_URL")
    assert check_service_url("http://ollama:11434", "OLLAMA_URL", frozenset({"ollama"})) == "http://ollama:11434"
    with pytest.raises(ConfigError):
        check_service_url("http://evil.example:11434", "OLLAMA_URL", frozenset({"ollama"}))


def test_ask_returns_the_support_check_per_sentence():
    with make_client(reply="Within 48 hours [1].") as c:
        body = c.post("/ask", json={"question": "How fast must a data breach be notified?"}).json()
    assert body["citations_ok"]
    assert body["support"][0]["flagged"] and body["support"][0]["missing_figures"] == ["48"]

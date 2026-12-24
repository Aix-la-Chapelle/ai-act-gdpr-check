import json

import httpx
import pytest

from ai_act_gdpr_check.answer import REFUSAL, ask, build_prompt, check_citations
from ai_act_gdpr_check.config import check_service_url, load_dotenv
from ai_act_gdpr_check.store import Hit

from fakes import CHUNKS

HITS = [Hit(CHUNKS[2], 0.8), Hit(CHUNKS[3], 0.5)]


def ollama(reply, seen=None):
    def handler(req):
        if seen is not None:
            seen.update(json.loads(req.content))
        return httpx.Response(200, json={
            "message": {"role": "assistant", "content": reply},
            "prompt_eval_count": 300, "prompt_eval_duration": 12_000_000_000,
            "eval_count": 50, "eval_duration": 5_000_000_000, "total_duration": 17_500_000_000})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_prompt_numbers_the_sources_with_citations():
    p = build_prompt("How fast?", HITS)
    assert p.startswith("Sources:\n\n[1] Act, gdpr:art33:p1: Title\n")
    assert "\n\n[2] Act, gdpr:art17:p1" in p and p.endswith("Question: How fast?")


def test_cited_answer_passes_the_citation_check_and_request_is_deterministic():
    seen = {}
    a = ask("How fast?", HITS, "http://127.0.0.1:11434", "llama3.2:3b",
            ollama("Within 72 hours [1].", seen))
    assert a.citations_ok and a.cited == [1] and not a.refused
    assert seen["options"]["temperature"] == 0 and seen["stream"] is False
    assert seen["messages"][0]["role"] == "system" and "ONLY the numbered sources" in seen["messages"][0]["content"]
    assert a.stats == {"prompt_tokens": 300, "prompt_seconds": 12.0, "answer_tokens": 50,
                       "answer_seconds": 5.0, "total_seconds": 17.5}


@pytest.mark.parametrize("reply, cited, invalid", [
    ("Within 72 hours.", [], []),            # no citation at all
    ("Within 72 hours [3].", [], [3]),       # cites a source it was not given
    ("Within 72 hours [1][3].", [1], [3]),
])
def test_unsupported_answers_fail_the_citation_check(reply, cited, invalid):
    a = ask("q", HITS, "http://127.0.0.1:11434", "m", ollama(reply))
    assert not a.citations_ok and (a.cited, a.invalid) == (cited, invalid)


def test_refusal():
    a = ask("q", HITS, "http://127.0.0.1:11434", "m", ollama(REFUSAL))
    assert a.refused and a.citations_ok


def test_no_sources_means_no_model_call():
    def boom(req):
        raise AssertionError("the model must not be called without sources")
    a = ask("q", [], "http://127.0.0.1:11434", "m", httpx.Client(transport=httpx.MockTransport(boom)))
    assert a.refused


def test_check_citations():
    assert check_citations("a [2] b [1][2] c [9]", 4) == ([1, 2], [9])


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:6333/", "https://example.org"])
def test_allowed_service_urls(url):
    assert check_service_url(url, "X") == url.rstrip("/")


@pytest.mark.parametrize("url", ["http://192.168.1.20:11434", "http://example.org", "ftp://x", "localhost:11434"])
def test_plain_http_to_another_machine_is_refused(url):
    with pytest.raises(ValueError):
        check_service_url(url, "OLLAMA_URL")


def test_dotenv_does_not_override_the_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nAICHECK_A=from_file\nAICHECK_B='quoted'\n")
    monkeypatch.setenv("AICHECK_A", "from_env")
    monkeypatch.delenv("AICHECK_B", raising=False)
    load_dotenv(env)
    import os
    assert os.environ["AICHECK_A"] == "from_env" and os.environ["AICHECK_B"] == "quoted"
    monkeypatch.delenv("AICHECK_B")


@pytest.mark.parametrize("reply", [
    "Annex III applies [1][9]. NO SOURCE FOUND for the GDPR part.",  # invented source hidden behind the refusal words
    "NO SOURCE FOUND, but probably high-risk.",
])
def test_only_an_exact_refusal_counts_as_refusal(reply):
    a = ask("q", HITS, "http://127.0.0.1:11434", "m", ollama(reply))
    assert not a.refused and not a.citations_ok


@pytest.mark.parametrize("reply", ["NO SOURCE FOUND", " NO SOURCE FOUND.\n"])
def test_exact_refusal_variants(reply):
    assert ask("q", HITS, "http://127.0.0.1:11434", "m", ollama(reply)).refused


def test_every_sentence_is_checked_against_its_source():
    good = ask("How fast?", HITS, "http://127.0.0.1:11434", "llama3.2:3b", ollama("Within 72 hours [1]."))
    assert good.support[0].verdict == "supported" and good.support_flagged == 0
    bad = ask("How fast?", HITS, "http://127.0.0.1:11434", "llama3.2:3b", ollama("Within 48 hours [1]."))
    assert bad.citations_ok and bad.support_flagged == 1  # cites a real source, but the figure is not in it
    assert bad.support[0].missing_figures == ["48"]
    refused = ask("How fast?", HITS, "http://127.0.0.1:11434", "llama3.2:3b", ollama(REFUSAL))
    assert refused.support == []

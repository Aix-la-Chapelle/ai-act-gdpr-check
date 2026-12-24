from pathlib import Path

from ai_act_gdpr_check import cli
from ai_act_gdpr_check.sources import SOURCES, Source

FIX = Path(__file__).parent / "fixtures"


def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("AICHECK_DATA_DIR", str(tmp_path))
    monkeypatch.setitem(SOURCES, "gdpr", Source("gdpr", "Copied Act", "0", articles=2, annexes=1))
    raw = tmp_path / "raw"
    raw.mkdir()
    return raw


def test_parse_uses_copied_text_and_ignores_an_empty_html_file(tmp_path, monkeypatch, capsys):
    raw = setup(tmp_path, monkeypatch)
    (raw / "gdpr.html").write_text("")  # what a failed browser save leaves behind
    (raw / "gdpr.txt").write_text((FIX / "copied_text.txt").read_text(encoding="utf-8"), encoding="utf-8")
    assert cli.main(["parse", "--law", "gdpr"]) == 0
    out = capsys.readouterr().out
    assert "read gdpr.txt: 2 articles, 1 annexes, 4 chunks" in out
    assert (tmp_path / "processed" / "gdpr.jsonl").read_text().count("\n") == 4


def test_parse_explains_what_to_do_when_the_text_is_missing(tmp_path, monkeypatch, capsys):
    raw = setup(tmp_path, monkeypatch)
    (raw / "gdpr.html").write_text("")
    assert cli.main(["parse", "--law", "gdpr"]) == 1
    err = capsys.readouterr().err
    assert "missing or empty" in err and "Ctrl+A" in err and "gdpr: gdpr:" not in err


def test_count_mismatch_fails(tmp_path, monkeypatch, capsys):
    raw = setup(tmp_path, monkeypatch)
    monkeypatch.setitem(SOURCES, "gdpr", Source("gdpr", "X", "0", articles=99, annexes=0))
    (raw / "gdpr.txt").write_text((FIX / "copied_text.txt").read_text(encoding="utf-8"), encoding="utf-8")
    assert cli.main(["parse", "--law", "gdpr"]) == 1
    err = capsys.readouterr().err
    assert "CHECK FAILED: expected 99 articles, found 2" in err and "nothing written" in err
    assert not (tmp_path / "processed" / "gdpr.jsonl").exists()


def test_eval_command_with_a_fake_model(tmp_path, monkeypatch, capsys):
    import json as _json

    from fakes import CHUNKS, FakeEmbedder, FakeReranker

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AICHECK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    monkeypatch.setattr(cli, "make_embedder", lambda key: FakeEmbedder())
    monkeypatch.setattr(cli, "make_reranker", lambda key: FakeReranker())
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "x.jsonl").write_text("\n".join(_json.dumps(c) for c in CHUNKS))
    q = tmp_path / "q.json"
    q.write_text(_json.dumps({"questions": [
        {"id": "q1", "question": "erasure of my personal data", "expected": ["gdpr:art17"]}]}))
    monkeypatch.setattr(cli, "QUESTIONS", q)
    assert cli.main(["eval", "--embedder", "fake", "-k", "2"]) == 0
    out = capsys.readouterr().out
    for strategy in ("dense", "bm25", "hybrid", "hybrid+rerank"):
        assert f"fake       {strategy}" in out
    assert len(list((tmp_path / "out" / "eval").glob("*_fake_*.json"))) == 4


def test_remote_plain_http_ollama_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OLLAMA_URL", "http://10.0.0.5:11434")
    assert cli.main(["ask", "anything"]) == 1
    assert "OLLAMA_URL must be" in capsys.readouterr().err


def test_services_not_running_give_a_clear_message(tmp_path, monkeypatch, capsys):
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "make_embedder", lambda key: None)

    def qdrant_down(*a, **k):
        raise ResponseHandlingException(ConnectionRefusedError("refused"))
    monkeypatch.setattr(cli, "cmd_search", qdrant_down)
    assert cli.main(["search", "x"]) == 1
    assert "Qdrant is not reachable" in capsys.readouterr().err

    def ollama_down(*a, **k):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(cli, "cmd_ask", ollama_down)
    assert cli.main(["ask", "x"]) == 1
    assert "Ollama is not reachable" in capsys.readouterr().err

    def bug(*a, **k):
        raise KeyError("a real bug must not be hidden")
    monkeypatch.setattr(cli, "cmd_ask", bug)
    import pytest
    with pytest.raises(KeyError):
        cli.main(["ask", "x"])


def test_serve_starts_uvicorn_on_localhost_by_default(tmp_path, monkeypatch):
    import uvicorn

    from ai_act_gdpr_check import api

    monkeypatch.chdir(tmp_path)
    seen = {}
    monkeypatch.setattr(api, "app_from_env", lambda: "the-app")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    assert cli.main(["serve"]) == 0
    assert seen == {"app": "the-app", "host": "127.0.0.1", "port": 8000, "access_log": False}


def test_serve_with_an_unreadable_key_file_gives_a_clear_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AICHECK_API_KEY_FILE", str(tmp_path / "missing.key"))
    assert cli.main(["serve"]) == 1
    assert "AICHECK_API_KEY_FILE cannot be read" in capsys.readouterr().err


def test_assess_interactive_saves_an_approved_report(tmp_path, monkeypatch, capsys):
    from fakes import FakeEmbedder, law_chunks
    from ai_act_gdpr_check.facts import Facts
    from ai_act_gdpr_check.store import Store, connect

    monkeypatch.chdir(tmp_path)
    store = Store(connect(":memory:"), FakeEmbedder())
    store.index(law_chunks())
    monkeypatch.setattr(cli, "assessment_store", lambda settings: store)
    monkeypatch.setattr(cli, "make_extractor", lambda settings, **kw: lambda d: Facts(role="deployer"))
    monkeypatch.setattr(cli, "wait_for_ollama", lambda url: None)
    # round 1: role (Enter accepts the suggestion), 4 prohibited practices, generates, area (typed by the person),
    # interacts, personal data; round 2: the 2 prohibitions that apply once it generates content;
    # then approve and a note
    replies = iter(["", "n", "n", "n", "n", "y", "none", "y", "n", "n", "n", "y", "checked"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))
    assert cli.main(["assess", "A website chatbot for product questions."]) == 0
    out = capsys.readouterr().out
    assert "Confirm the model's suggestions" in out and "APPROVED." in out
    saved = list((tmp_path / "out" / "assessments").glob("*.md"))
    text = saved[0].read_text()
    assert "(APPROVED by reviewer; not legal advice)" in text and "**Reviewer note:** checked" in text
    assert "transparency obligations" in text


def test_assess_eval_reports_both_numbers(tmp_path, monkeypatch, capsys):
    import json as _json
    from pathlib import Path as _Path

    from fakes import FakeEmbedder, law_chunks
    from ai_act_gdpr_check.facts import Facts
    from ai_act_gdpr_check.store import Store, connect

    monkeypatch.chdir(tmp_path)
    store = Store(connect(":memory:"), FakeEmbedder())
    store.index(law_chunks())
    cases = _json.loads((_Path(cli.__file__).parents[2] / "eval" / "use_cases.json").read_text())["cases"]
    monkeypatch.setattr(cli, "assessment_store", lambda settings: store)
    # a weak model: gets nothing from the description, so everything is asked
    monkeypatch.setattr(cli, "make_extractor", lambda settings, **kw: lambda d: Facts())
    monkeypatch.setattr(cli, "wait_for_ollama", lambda url: None)
    assert cli.main(["assess-eval"]) == 0
    out = capsys.readouterr().out
    assert "Rules with the correct facts: 12 of 12" in out
    assert out.count("Risk class right: 12 of 12") == 3  # plain trusted, grounded trusted, grounded confirmed
    assert "plain form, trusted: 0 facts filled in wrongly, 0 of them asked and corrected; used without asking: 0" in out


def test_service_hint_names_the_cloud_model_not_ollama(monkeypatch):
    import httpx

    from ai_act_gdpr_check.cli import service_hint

    monkeypatch.setenv("AICHECK_LLM", "nvidia")
    hint = service_hint(httpx.ReadTimeout("timed out"))
    assert "NVIDIA" in hint and "Ollama" not in hint and "in time" in hint
    monkeypatch.setenv("AICHECK_LLM", "ollama")
    assert "Ollama" in service_hint(httpx.ConnectError("refused"))


def test_support_eval_reports_catches_and_false_alarms(tmp_path, monkeypatch, capsys):
    import json as _json

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "eval").mkdir()
    chunks = [{"id": "a:art1", "citation": "Act, Article 1", "title": "Logs",
               "text": "Deployers shall keep logs for at least six months."},
              {"id": "a:art2", "citation": "Act, Article 2", "title": "Fines",
               "text": "Fines of up to EUR 35 000 000 apply."}]
    (tmp_path / "data" / "processed" / "a.jsonl").write_text("\n".join(_json.dumps(c) for c in chunks))
    cases = [{"id": "s", "kind": "supported", "label": "supported", "sources": ["a:art1", "a:art2"],
              "answer": "Deployers keep logs for at least six months [1]."},
             {"id": "f", "kind": "changed_figure", "label": "unsupported", "sources": ["a:art1", "a:art2"],
              "answer": "Fines of up to EUR 30 million apply [2]."},
             {"id": "w", "kind": "wrong_source", "label": "unsupported", "sources": ["a:art1", "a:art2"],
              "answer": "Deployers keep logs [2]."}]
    (tmp_path / "eval" / "faithfulness_cases.json").write_text(_json.dumps({"cases": cases}))
    assert cli.main(["support-eval", "--scorer", "coverage"]) == 0
    out = capsys.readouterr().out
    assert "figures only" in out and "changed figures caught: 1 of 1" in out
    assert "false alarms on correct statements: 0 of 1" in out and "wrong source numbers caught: 1 of 1" in out
    assert list((tmp_path / "out" / "eval").glob("*_support.json"))


def test_the_support_cases_are_well_formed():
    import json as _json
    from pathlib import Path as _Path

    cases = _json.loads((_Path(__file__).parents[1] / "eval" / "faithfulness_cases.json").read_text())["cases"]
    assert len({c["id"] for c in cases}) == len(cases) == 38
    for c in cases:
        assert c["label"] == ("supported" if c["kind"] == "supported" else "unsupported")
        assert len(c["sources"]) == 4 and all(s.startswith("ai_act:") for s in c["sources"])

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
    assert "CHECK FAILED: expected 99 articles, found 2" in capsys.readouterr().err

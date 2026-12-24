from pathlib import Path

import pytest

from ai_act_gdpr_check.parse import ParseError, _pack, html_to_lines, parse, split_units
from ai_act_gdpr_check.sources import SOURCES, Source

FIX = Path(__file__).parent / "fixtures"
NEW = Source("test_new", "Test Act", "00000X0000", articles=3, annexes=1)
OLD = Source("test_old", "Old Act", "00000X0001", articles=2, annexes=0)


def load(name):
    return (FIX / name).read_text(encoding="utf-8")


def by_id(chunks):
    return {c.id: c for c in chunks}


def test_new_layout_structure_matches_expected_counts():
    chunks, problems = parse(load("new_layout.html"), NEW)
    assert problems == []
    assert [c.id for c in chunks] == [
        "test_new:art1:p1", "test_new:art1:p2", "test_new:art2", "test_new:art3",
        "test_new:annexI:p1", "test_new:annexI:p2",
    ]


def test_new_layout_text_and_metadata():
    c = by_id(parse(load("new_layout.html"), NEW)[0])
    p1 = c["test_new:art1:p1"]
    assert p1.title == "Subject matter"
    assert p1.chapter == "Chapter I: GENERAL PROVISIONS"
    assert "rules for test systems" in p1.text  # inline markup stays in the sentence
    assert c["test_new:art1:p2"].text == "2. It applies to:\n(a) providers;\n(b) deployers."
    assert p1.citation == "Test Act, Article 1(1)"
    assert c["test_new:art2"].chapter == "Chapter II: PROHIBITED PRACTICES"


def test_quoted_article_inside_an_amendment_is_body_text():
    c = by_id(parse(load("new_layout.html"), NEW)[0])
    assert "Article 1\n‘Quoted text" in c["test_new:art2"].text


def test_section_headings_signatures_and_footnotes_are_dropped():
    text = "\n".join(ch.text for ch in parse(load("new_layout.html"), NEW)[0])
    assert "SECTION 1" not in text and "General rules" not in text
    assert "Done at" not in text and "The President" not in text
    assert "OJ C 1" not in text


def test_annex_points():
    c = by_id(parse(load("new_layout.html"), NEW)[0])
    annex = [ch for ch in c.values() if ch.kind == "annex"]
    assert {ch.number for ch in annex} == {"I"}
    assert annex[0].title == "High-risk areas"
    assert "(a) recruitment and selection." in annex[0].text
    assert annex[0].citation.endswith("Annex I, point 1")


def test_old_layout():
    chunks, problems = parse(load("old_layout.html"), OLD)
    assert problems == []
    c = by_id(chunks)
    assert c["test_old:art1:p1"].text == "1. This Regulation lays down rules on two lines."
    assert c["test_old:art2"].title == "Definitions"
    assert "(1) ‘personal data’ means any information;" in c["test_old:art2"].text
    assert "Transparency" not in c["test_old:art1:p2"].text
    assert "For the Council" not in c["test_old:art2"].text


def test_count_mismatch_is_reported():
    wrong = Source("x", "X", "0", articles=5, annexes=0)
    _, problems = parse(load("new_layout.html"), wrong)
    assert "expected 5 articles, found 3" in problems
    assert "expected 0 annexes, found 1" in problems


def test_page_without_enacting_terms_is_refused():
    with pytest.raises(ParseError):
        split_units(html_to_lines("<p>Please enable JavaScript</p>"), NEW)


def test_long_paragraphs_are_split_below_the_limit():
    items = [f"({i}) " + "x" * 400 for i in range(10)]
    parts = _pack(items, limit=1500)
    assert len(parts) > 1
    assert all(len(p) <= 1500 for p in parts)
    assert "\n".join(parts) == "\n".join(items)


def test_known_sources():
    assert SOURCES["ai_act"].url.endswith("CELEX:02024R1689-20260727")  # consolidated text with 2026/1744
    assert (SOURCES["ai_act"].articles, SOURCES["ai_act"].annexes) == (119, 14)
    assert SOURCES["gdpr"].url.endswith("CELEX:32016R0679")
    assert (SOURCES["gdpr"].articles, SOURCES["gdpr"].annexes) == (99, 0)


COPIED = Source("test_txt", "Copied Act", "00000X0002", articles=2, annexes=1)


def test_text_copied_from_a_browser():
    chunks, problems = parse(load("copied_text.txt"), COPIED, is_html=False)
    assert problems == []
    c = by_id(chunks)
    assert list(c) == ["test_txt:art1:p1", "test_txt:art1:p2", "test_txt:art2", "test_txt:annexI:p1"]
    assert c["test_txt:art1:p2"].text == "2. It applies to:\n(a) providers;\n(b) deployers."
    assert c["test_txt:art1:p1"].chapter == "Chapter I: GENERAL PROVISIONS"
    assert "Done at" not in c["test_txt:art2"].text and "OJ C" not in c["test_txt:art2"].text


def test_page_footer_is_dropped():
    text = by_id(parse(load("copied_text.txt"), COPIED, is_html=False)[0])["test_txt:annexI:p1"].text
    assert text == "1. Employment."


def test_chunk_limit_holds_even_without_point_breaks():
    long_item = " ".join(f"Sentence number {i} explains an obligation in some detail." for i in range(60))
    parts = _pack(["1. Intro.", long_item], limit=400)
    assert all(len(p) <= 400 for p in parts)
    assert " ".join(" ".join(p.split("\n")) for p in parts).split() == f"1. Intro. {long_item}".split()


def test_a_single_endless_sentence_is_cut_at_spaces():
    parts = _pack(["word " * 500], limit=300)
    assert all(len(p) <= 300 for p in parts) and sum(p.count("word") for p in parts) == 500


CONSOLIDATED = Source("test_cons", "Consolidated Act", "00000X0003-20260727", articles=3, annexes=1,
                      start_marker="(Text with EEA relevance)")


def test_consolidated_text_with_change_markers_letter_articles_and_paragraphs():
    chunks, problems = parse(load("consolidated_text.txt"), CONSOLIDATED, is_html=False)
    assert problems == []
    c = by_id(chunks)
    assert list(c) == ["test_cons:art1:p1", "test_cons:art1:p2", "test_cons:art1a", "test_cons:art2:p1",
                       "test_cons:art2:p1a", "test_cons:art2:p3", "test_cons:annexI:p1"]
    assert not any("\u25bc" in x.text for x in chunks)  # ▼B / ▼M1 markers are not law text
    assert c["test_cons:art1:p2"].text == "2. It applies to:\n(a) providers;\n(aa) importers;\n(b) deployers."
    assert "(ba) generating intimate images" in c["test_cons:art2:p1"].text
    assert c["test_cons:art1a"].title == "Literacy"  # the trailing ' of the consolidated layout is removed


def test_a_skipped_article_number_is_still_reported():
    text = load("consolidated_text.txt").replace("Article 2\n", "Article 4\n")
    problems = parse(text, CONSOLIDATED, is_html=False)[1]
    assert problems  # one deleted paragraph is tolerated, a missing article is not

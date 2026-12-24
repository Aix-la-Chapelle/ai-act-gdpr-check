"""Turn a EUR-Lex HTML page into citable chunks: one per article paragraph or annex point.

The parser works on the page text, not on EUR-Lex CSS classes, so it handles the
older (GDPR, 2016) and newer (AI Act, 2024) EUR-Lex layouts the same way. It checks
its own result against the known number of articles and annexes.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from bs4 import BeautifulSoup

from .sources import Source

BLOCK_TAGS = ["p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "table", "dt", "dd"]
MAX_CHARS = 1500  # keep chunks short: on a laptop CPU the prompt length is the bottleneck

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII",
         "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"]

RE_ARTICLE = re.compile(r"^Article (\d+)([a-z]?)$")
RE_ANNEX = re.compile(r"^ANNEX ([IVXL]+)$")
RE_CHAPTER = re.compile(r"^CHAPTER ([IVXL]+)$")
RE_SECTION = re.compile(r"^SECTION (\d+|[IVXL]+)$", re.IGNORECASE)
RE_PARAGRAPH = re.compile(r"^(\d+)([a-z]?)\.\s+(.+)$")
RE_PARAGRAPH_ALONE = re.compile(r"^(\d+[a-z]?)\.$")
RE_POINT_ALONE = re.compile(r"^\((?:[a-z]{1,2}|[ivxl]+|\d+)\)$")
RE_FOOTNOTE = re.compile(r"^\(\d+\)\s+OJ\b")
RE_PAGE_FOOTER = re.compile(r"^(ELI: http\S+|ISSN \d{4}-\d{3}[\dX].*)$")
# change markers in consolidated texts: ▼B (base act), ▼M1 (first amendment), ▼M1 —— (text deleted)
RE_CHANGE_MARKER = re.compile(r"^[\u25ba\u25bc][A-Z]\d*\b")


class ParseError(ValueError):
    pass


@dataclass
class Unit:
    kind: str  # "article" or "annex"
    number: str  # "5" or "III"
    title: str = ""
    chapter: str = ""
    lines: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    id: str
    law: str
    source: str
    kind: str
    number: str
    title: str
    chapter: str
    paragraph: str  # "" when the unit has no numbered paragraphs
    part: int  # 1-based; >1 only when a long paragraph was split
    text: str
    url: str

    @property
    def citation(self) -> str:
        unit = f"Article {self.number}" if self.kind == "article" else f"Annex {self.number}"
        where = f"({self.paragraph})" if self.paragraph and self.kind == "article" else ""
        point = f", point {self.paragraph}" if self.paragraph and self.kind == "annex" else ""
        return f"{self.source}, {unit}{where}{point}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citation"] = self.citation
        return d


def html_to_lines(html: str) -> list[str]:
    """Page text with one line per block element; inline markup stays inside its sentence."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "head"]):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with(" ")
    for td in soup.find_all(["td", "th"]):
        td.append(" ")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append("\n")
    lines = []
    for raw in soup.get_text().split("\n"):
        line = " ".join(raw.replace("\xa0", " ").split())
        if line:
            lines.append(line)
    return lines


def text_to_lines(text: str) -> list[str]:
    """Lines of page text copied from a browser (Ctrl+A, Ctrl+C), one per line."""
    lines = []
    for raw in text.split("\n"):
        line = " ".join(raw.replace("\xa0", " ").split())
        if line:
            lines.append(line)
    return lines


def split_units(lines: list[str], src: Source) -> list[Unit]:
    """Walk the enacting terms and annexes; accept headings only in their expected order."""
    lines = [l for l in lines if not RE_CHANGE_MARKER.match(l)]
    try:
        start = next(i for i, l in enumerate(lines) if src.start_marker in l)
    except StopIteration:
        raise ParseError(f"{src.key}: start of the articles not found; is this the regulation page?")

    units: list[Unit] = []
    current: Unit | None = None
    chapter = ""
    last_article, last_letter, next_annex = 0, "", 0
    i = start + 1
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""

        m = RE_ARTICLE.match(line)
        if m and _next_article(last_article, last_letter, int(m.group(1)), m.group(2)):
            current = Unit("article", m.group(1) + m.group(2), title=nxt.rstrip("'"), chapter=chapter)
            units.append(current)
            last_article, last_letter = int(m.group(1)), m.group(2)
            i += 2
            continue

        m = RE_ANNEX.match(line)
        if m and next_annex < len(ROMAN) and m.group(1) == ROMAN[next_annex]:
            current = Unit("annex", m.group(1), title=nxt)
            units.append(current)
            next_annex += 1
            i += 2
            continue

        m = RE_CHAPTER.match(line)
        if m and (current is None or current.kind == "article"):
            chapter = f"Chapter {m.group(1)}: {nxt}"
            i += 2
            continue

        if RE_SECTION.match(line) and (current is None or current.kind == "article"):
            i += 2  # section heading and its title belong to no article
            continue

        if line.startswith("Done at "):
            current = None  # signatures follow; annexes, if any, start with their own heading
        elif RE_FOOTNOTE.match(line):
            current = None  # footnotes at the end of the page
        elif RE_PAGE_FOOTER.match(line):
            pass  # EUR-Lex page footer
        elif current is not None:
            current.lines.append(line)
        i += 1
    return units


def _next_article(last: int, last_letter: str, number: int, letter: str, gap: int = 0) -> bool:
    """Headings must come in order: 4, then 4a (inserted by an amendment), then 5.

    Used for articles and for paragraphs (1, 1a, 1b, 2). With gap=1, one number may be
    missing: an amendment can delete a paragraph or point (for example Article 10(5))."""
    if not letter:
        return last + 1 <= number <= last + 1 + gap
    expected = "a" if not last_letter else chr(ord(last_letter) + 1)
    return number == last and letter == expected


def _paragraphs(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Group lines into numbered paragraphs; a lone point marker joins the line after it."""
    merged: list[str] = []
    pending = ""
    for line in lines:
        if RE_POINT_ALONE.match(line) or RE_PARAGRAPH_ALONE.match(line):
            pending = (pending + " " + line).strip()
            continue
        merged.append((pending + " " + line).strip() if pending else line)
        pending = ""
    if pending:
        merged.append(pending)

    groups: list[tuple[str, list[str]]] = []
    last, last_letter = 0, ""
    for line in merged:
        m = RE_PARAGRAPH.match(line)
        if m and _next_article(last, last_letter, int(m.group(1)), m.group(2), gap=1):
            groups.append((m.group(1) + m.group(2), [line]))
            last, last_letter = int(m.group(1)), m.group(2)
        elif groups:
            groups[-1][1].append(line)
        else:
            groups.append(("", [line]))
    return groups


def _split_long(item: str, limit: int) -> list[str]:
    """Split one over-long item at sentence ends, then at spaces, so no piece exceeds the limit."""
    if len(item) <= limit:
        return [item]
    pieces: list[str] = []
    buf = ""
    for sentence in re.split(r"(?<=[.;:])\s+", item):
        while len(sentence) > limit:  # a single sentence longer than the limit: cut at a space
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(sentence[:cut].rstrip())
            sentence = sentence[cut:].lstrip()
        if buf and len(buf) + 1 + len(sentence) > limit:
            pieces.append(buf)
            buf = sentence
        else:
            buf = f"{buf} {sentence}".strip()
    if buf:
        pieces.append(buf)
    return pieces


def _pack(items: list[str], limit: int = MAX_CHARS) -> list[str]:
    """Join items into parts of at most `limit` characters, breaking only between items."""
    items = [piece for item in items for piece in _split_long(item, limit)]
    parts: list[str] = []
    buf: list[str] = []
    size = 0
    for item in items:
        if buf and size + len(item) + 1 > limit:
            parts.append("\n".join(buf))
            buf, size = [], 0
        buf.append(item)
        size += len(item) + 1
    if buf:
        parts.append("\n".join(buf))
    return parts


def to_chunks(units: list[Unit], src: Source) -> list[Chunk]:
    chunks: list[Chunk] = []
    for u in units:
        tag = "art" if u.kind == "article" else "annex"
        for para, items in _paragraphs(u.lines):
            for n, text in enumerate(_pack(items), start=1):
                cid = f"{src.key}:{tag}{u.number}" + (f":p{para}" if para else "") + (f":{n}" if n > 1 else "")
                chunks.append(Chunk(cid, src.key, src.name, u.kind, u.number, u.title, u.chapter,
                                    para, n, text, src.url))
    return chunks


def check(units: list[Unit], src: Source) -> list[str]:
    """Problems found by comparing the parse with the known structure of the text."""
    problems = []
    arts = [u for u in units if u.kind == "article"]
    annexes = [u for u in units if u.kind == "annex"]
    if len(arts) != src.articles:
        problems.append(f"expected {src.articles} articles, found {len(arts)}")
    if len(annexes) != src.annexes:
        problems.append(f"expected {src.annexes} annexes, found {len(annexes)}")
    empty = [u.number for u in units if not u.lines]
    if empty:
        problems.append(f"units without text: {', '.join(empty[:10])}")
    return problems


def parse(content: str, src: Source, is_html: bool = True) -> tuple[list[Chunk], list[str]]:
    """Parse a saved EUR-Lex page (HTML) or its copied text (is_html=False)."""
    lines = html_to_lines(content) if is_html else text_to_lines(content)
    units = split_units(lines, src)
    return to_chunks(units, src), check(units, src)

"""The legal texts this project works with, and what a correct parse must contain."""

from __future__ import annotations

from dataclasses import dataclass

EUR_LEX_HTML = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}"


@dataclass(frozen=True)
class Source:
    key: str  # short id used in file names and chunk ids
    name: str  # human-readable name used in citations
    celex: str  # EUR-Lex document number
    articles: int  # number of articles in the text (letter articles such as 4a included)
    annexes: int  # number of annexes in the text
    # the line after which the articles start: the end of the preamble in an adopted text;
    # a consolidated text has no preamble, so its title block ends with "(Text with EEA relevance)"
    start_marker: str = "HAVE ADOPTED THIS REGULATION"

    @property
    def url(self) -> str:
        return EUR_LEX_HTML.format(celex=self.celex)


SOURCES: dict[str, Source] = {
    # Consolidated text of 27 July 2026: the AI Act as amended by Regulation (EU) 2026/1744
    # (Digital Omnibus on AI). Only the Official Journal texts are authentic.
    "ai_act": Source("ai_act", "EU AI Act (Regulation (EU) 2024/1689, consolidated text of 27.7.2026)",
                     "02024R1689-20260727", 119, 14, start_marker="(Text with EEA relevance)"),
    "gdpr": Source("gdpr", "GDPR (Regulation (EU) 2016/679)", "32016R0679", 99, 0),
}

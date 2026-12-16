"""The legal texts this project works with, and what a correct parse must contain."""

from __future__ import annotations

from dataclasses import dataclass

EUR_LEX_HTML = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}"


@dataclass(frozen=True)
class Source:
    key: str  # short id used in file names and chunk ids
    name: str  # human-readable name used in citations
    celex: str  # EUR-Lex document number
    articles: int  # number of articles in the adopted text
    annexes: int  # number of annexes in the adopted text

    @property
    def url(self) -> str:
        return EUR_LEX_HTML.format(celex=self.celex)


SOURCES: dict[str, Source] = {
    "ai_act": Source("ai_act", "EU AI Act (Regulation (EU) 2024/1689)", "32024R1689", 113, 13),
    "gdpr": Source("gdpr", "GDPR (Regulation (EU) 2016/679)", "32016R0679", 99, 0),
}

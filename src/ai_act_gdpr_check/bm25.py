"""Keyword vectors for BM25 search in Qdrant.

Documents get BM25 term-frequency weights; Qdrant adds the inverse document
frequency itself (sparse vector with the IDF modifier). Words are lower-cased,
stop words dropped and reduced to their stem, so "applications" and "applicants"
both match "applic". Pure Python: nothing to download.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter

import snowballstemmer

K1, B = 1.2, 0.75

STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has
have having he her here hers him his how i if in into is it its itself just me more most my no nor
not now of off on once only or other our ours out over own same she should so some such than that the
their them then there these they this those through to too under until up very was we were what when
where which while who whom why will with would you your shall thereof therein thereto referred
""".split())

_stem = snowballstemmer.stemmer("english").stemWord
_WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS and len(w) > 1]


def term_id(term: str) -> int:
    return zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF


def document_vectors(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    """BM25 term weights per document; the average length is taken over these documents."""
    toks = [tokens(t) for t in texts]
    avg = (sum(len(t) for t in toks) / len(toks)) if toks else 1.0
    out = []
    for t in toks:
        counts = Counter(term_id(x) for x in t)
        norm = K1 * (1 - B + B * len(t) / avg)
        ids = sorted(counts)
        out.append((ids, [counts[i] * (K1 + 1) / (counts[i] + norm) for i in ids]))
    return out


def query_vector(text: str) -> tuple[list[int], list[float]]:
    ids = sorted({term_id(x) for x in tokens(text)})
    return ids, [1.0] * len(ids)

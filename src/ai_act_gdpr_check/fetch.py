"""Download the legal texts from EUR-Lex into data/raw/.

The texts are not stored in this repository; every user gets them from the
official source. EUR-Lex often answers scripted downloads with an empty
"HTTP 202" bot-check page; then the user copies the page text from a browser.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .sources import Source

# Says what the tool is and where its code is; nothing about the person running it.
USER_AGENT = "ai-act-gdpr-check/0.8.0 (+https://github.com/Aix-la-Chapelle/ai-act-gdpr-check)"


class FetchError(RuntimeError):
    pass


def manual_instructions(src: Source, raw_dir: Path) -> str:
    return (
        f"Copy it from a browser instead:\n"
        f"  1. Open {src.url} and wait until the text is shown\n"
        f"  2. Select all (Ctrl+A), copy (Ctrl+C), paste into a text editor\n"
        f"  3. Save it as {raw_dir / (src.key + '.txt')}\n"
        f"  4. Run: aicheck parse"
    )


def looks_like_regulation(html: str, src: Source) -> bool:
    """The page contains the text itself, not a bot check or an error page."""
    return src.start_marker in html and "Article 1" in html


def is_europa_host(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return host == "europa.eu" or host.endswith(".europa.eu")


def fetch(src: Source, raw_dir: Path, client: httpx.Client | None = None) -> Path:
    """Download one text, check it is the regulation, save it atomically, record its hash."""
    own = client is None
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60
    )
    try:
        resp = client.get(src.url)
    except httpx.HTTPError as exc:
        raise FetchError(f"download failed ({exc.__class__.__name__}).") from exc
    finally:
        if own:
            client.close()

    if not is_europa_host(str(resp.url)):
        raise FetchError(f"redirected away from europa.eu ({resp.url.host}); not saved.")
    if resp.status_code != 200 or not looks_like_regulation(resp.text, src):
        raise FetchError(
            f"EUR-Lex did not return the regulation text "
            f"(HTTP {resp.status_code}). {manual_instructions(src, raw_dir)}"
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"{src.key}.html"
    part = target.with_suffix(".html.part")
    part.write_bytes(resp.content)
    os.replace(part, target)
    record(src, target)
    return target


def record(src: Source, path: Path) -> dict:
    """Write the hash and date of a saved text to data/raw/manifest.json."""
    data = path.read_bytes()
    entry = {
        "source": src.name,
        "celex": src.celex,
        "url": src.url,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "saved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
    }
    manifest = path.parent / "manifest.json"
    entries = json.loads(manifest.read_text()) if manifest.exists() else {}
    entries[src.key] = entry
    manifest.write_text(json.dumps(entries, indent=2) + "\n")
    return entry

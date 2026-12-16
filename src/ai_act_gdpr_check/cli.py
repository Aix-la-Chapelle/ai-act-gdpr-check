"""Command line: aicheck fetch | parse."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .fetch import FetchError, fetch, manual_instructions, record
from .parse import ParseError, parse
from .sources import SOURCES


def data_dir() -> Path:
    return Path(os.environ.get("AICHECK_DATA_DIR", "data"))


def cmd_fetch(keys: list[str]) -> int:
    raw = data_dir() / "raw"
    failed = 0
    for key in keys:
        try:
            path = fetch(SOURCES[key], raw)
            print(f"{key}: saved {path} ({path.stat().st_size:,} bytes)")
        except FetchError as exc:
            failed += 1
            print(f"{key}: {exc}", file=sys.stderr)
    return 1 if failed else 0


def cmd_parse(keys: list[str]) -> int:
    raw, out = data_dir() / "raw", data_dir() / "processed"
    out.mkdir(parents=True, exist_ok=True)
    status = 0
    for key in keys:
        src = SOURCES[key]
        candidates = [raw / f"{key}.txt", raw / f"{key}.html"]  # copied text wins if both exist
        path = next((c for c in candidates if c.exists() and c.stat().st_size > 0), None)
        if path is None:
            print(f"{key}: no text found in {raw} (missing or empty). "
                  f"{manual_instructions(src, raw)}", file=sys.stderr)
            status = 1
            continue
        try:
            content = path.read_bytes().decode("utf-8", errors="replace")
            chunks, problems = parse(content, src, is_html=path.suffix == ".html")
        except ParseError as exc:
            print(f"{key}: {exc}", file=sys.stderr)
            status = 1
            continue
        record(src, path)  # also covers pages saved by hand from a browser
        target = out / f"{key}.jsonl"
        with target.open("w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        arts = len({c.number for c in chunks if c.kind == "article"})
        annexes = len({c.number for c in chunks if c.kind == "annex"})
        longest = max((len(c.text) for c in chunks), default=0)
        print(f"{key}: read {path.name}: {arts} articles, {annexes} annexes, {len(chunks)} chunks "
              f"(longest {longest} characters) -> {target}")
        if chunks:
            print(f"  last chunk {chunks[-1].citation}: ...{chunks[-1].text[-120:]!r}")
        for p in problems:
            print(f"  CHECK FAILED: {p}", file=sys.stderr)
            status = 1
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aicheck", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "parse"):
        p = sub.add_parser(name)
        p.add_argument("--law", choices=[*SOURCES, "all"], default="all")
    args = ap.parse_args(argv)
    keys = list(SOURCES) if args.law == "all" else [args.law]
    return cmd_fetch(keys) if args.cmd == "fetch" else cmd_parse(keys)


if __name__ == "__main__":
    sys.exit(main())

"""Command line: aicheck fetch | parse | index | search | eval | ask."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .config import Settings, load_dotenv
from .errors import SetupError
from .fetch import FetchError, fetch, manual_instructions, record
from .parse import ParseError, parse
from .sources import SOURCES

QUESTIONS = Path(__file__).resolve().parents[2] / "eval" / "retrieval_questions.json"


def make_embedder(key: str):
    """Replaced in tests; loads a Hugging Face model otherwise."""
    from .embed import FastEmbedder

    return FastEmbedder(key)


def make_reranker(key: str):
    """Replaced in tests; loads a Hugging Face model otherwise."""
    from .rerank import CrossEncoderReranker

    return CrossEncoderReranker(key)


def open_store(settings: Settings, key: str):
    from .store import Store, connect

    return Store(connect(settings.qdrant_url), make_embedder(key))


def retriever(store, strategy: str, reranker_key: str, cache: dict | None = None):
    from .retrieve import Retriever

    rr = None
    if strategy.endswith("+rerank"):
        cache = {} if cache is None else cache
        rr = cache.get(reranker_key) or cache.setdefault(reranker_key, make_reranker(reranker_key))
    return Retriever(store, strategy, rr)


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
        if problems:
            for p in problems:
                print(f"{key}: CHECK FAILED: {p}", file=sys.stderr)
            print(f"{key}: nothing written; the text does not match the known structure.", file=sys.stderr)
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
    return status


def cmd_index(settings: Settings, keys: list[str]) -> int:
    from .store import load_chunks

    chunks = load_chunks(settings.data_dir)
    for key in keys:
        t0 = time.perf_counter()
        store = open_store(settings, key)
        loaded = time.perf_counter() - t0
        n = store.index(chunks)
        print(f"{key}: {n} chunks indexed in {time.perf_counter() - t0 - loaded:.0f} s "
              f"(model load {loaded:.0f} s) -> collection {store.collection}")
    return 0


def cmd_search(settings: Settings, key: str, strategy: str, question: str, k: int) -> int:
    r = retriever(open_store(settings, key), strategy, settings.reranker)
    for rank, h in enumerate(r.search(question, k), start=1):
        print(f"{rank}. {h.score:.3f}  {h.chunk['citation']}: {h.chunk['title']}")
        print(f"   {h.chunk['text'][:200]!r}")
    return 0


def cmd_eval(settings: Settings, keys: list[str], strategies: list[str], k: int, reindex: bool) -> int:
    from .evaluate import evaluate, load_questions
    from .store import load_chunks

    questions = load_questions(QUESTIONS)
    out = Path("out") / "eval"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    depth = 20
    print(f"{len(questions)} questions, k={k}, candidates={depth}, reranker={settings.reranker}")
    print(f"{'embedder':10} {'strategy':14} {'hit@1':>6} {'hit@' + str(k):>6} {'hit@' + str(depth):>7} "
          f"{'MRR':>6} {'s/query':>8} {'index s':>8}")
    rerankers: dict = {}
    for key in keys:
        store = open_store(settings, key)
        index_s = None
        if reindex or not store.exists():
            t0 = time.perf_counter()
            store.index(load_chunks(settings.data_dir))
            index_s = time.perf_counter() - t0
        for strategy in strategies:
            r = retriever(store, strategy, settings.reranker, rerankers)
            rep = evaluate(r, questions, k, depth)
            s = rep.summary()
            print(f"{key:10} {strategy:14} {s['hit@1']:>6.2f} {s[f'hit@{k}']:>6.2f} {s[f'hit@{depth}']:>7.2f} "
                  f"{s['mrr']:>6.2f} {s['mean_query_seconds']:>8.3f} {'-' if index_s is None else round(index_s):>8}")
            for row in rep.rows:
                if not row["rank"] or row["rank"] > k:
                    print(f"   miss {row['id']}: expected {row['expected']}, got {row['returned'][:2]}")
            (out / f"{stamp}_{key}_{strategy}.json").write_text(json.dumps(
                {"embedder": key, "strategy": r.name, "summary": s, "index_seconds": index_s,
                 "rows": rep.rows}, indent=2))
            index_s = None
    print(f"details: {out}/")
    return 0


def cmd_serve(host: str, port: int) -> int:
    import uvicorn

    from .api import app_from_env

    if host not in ("127.0.0.1", "localhost", "::1"):
        print(f"note: listening on {host}; anyone who can reach this address can use the API"
              f"{'' if os.environ.get('AICHECK_API_KEY_FILE') else ' (no API key set)'}", file=sys.stderr)
    # access_log=False: request lines are not needed, and questions never appear in logs anyway
    uvicorn.run(app_from_env(), host=host, port=port, access_log=False)
    return 0


def cmd_ask(settings: Settings, key: str, strategy: str, question: str, k: int) -> int:
    from .answer import ask

    t0 = time.perf_counter()
    hits = retriever(open_store(settings, key), strategy, settings.reranker).search(question, k)
    retrieval_s = time.perf_counter() - t0
    print(f"Retrieved {len(hits)} sources in {retrieval_s:.1f} s; asking {settings.ollama_model} "
          f"(on a laptop CPU this can take a minute or two)...\n")
    ans = ask(question, hits, settings.ollama_url, settings.ollama_model)
    print(ans.text + "\n")
    if ans.refused:
        print("Refused: the sources do not answer the question.")
    elif ans.citations_ok:
        print("Citation check passed: the answer cites only sources it was given. "
              "Whether each source supports the statement is for the reviewer to check.")
    else:
        print(f"CITATION CHECK FAILED (cited {ans.cited or 'nothing'}, invalid {ans.invalid or 'none'}). "
              f"Do not rely on this answer.")
    print("Sources:")
    for i, h in enumerate(hits, start=1):
        mark = "*" if i in ans.cited else " "
        print(f" {mark}[{i}] {h.chunk['citation']}: {h.chunk['title']} ({h.score:.3f})")
    print(f"\nDraft for human review, not legal advice. Timing: {ans.stats}")
    return 0 if ans.citations_ok else 2


def service_hint(exc: Exception) -> str | None:
    """A readable message for failures of Ollama or Qdrant; None for anything else."""
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    if isinstance(exc, (ResponseHandlingException, UnexpectedResponse)):
        return "Qdrant is not reachable or returned an error; is it running? (sudo docker compose up -d)"
    if isinstance(exc, httpx.HTTPStatusError):
        return (f"Ollama returned HTTP {exc.response.status_code}; is the model pulled? "
                f"(sudo docker compose exec ollama ollama pull <model>)")
    if isinstance(exc, httpx.HTTPError):
        return "Ollama is not reachable; is it running? (sudo docker compose up -d)"
    return None


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="aicheck", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "parse"):
        p = sub.add_parser(name)
        p.add_argument("--law", choices=[*SOURCES, "all"], default="all")
    p = sub.add_parser("index", help="embed all chunks into Qdrant")
    p.add_argument("--embedder", help="model key, or several separated by commas")
    for name, helptext in (("search", "show the best chunks for a question"),
                           ("ask", "answer a question from the sources, with citations")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("question")
        p.add_argument("--embedder")
        p.add_argument("--strategy", help="dense, bm25, hybrid or hybrid+rerank")
        p.add_argument("--reranker")
        p.add_argument("-k", type=int)
    p = sub.add_parser("serve", help="run the HTTP API (FastAPI)")
    p.add_argument("--host", default="127.0.0.1", help="default: this computer only")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("eval", help="measure retrieval on eval/retrieval_questions.json")
    p.add_argument("--embedder", help="model key, or several separated by commas")
    p.add_argument("--strategy", help="one or several of dense,bm25,hybrid,hybrid+rerank")
    p.add_argument("--reranker")
    p.add_argument("-k", type=int)
    p.add_argument("--reindex", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd in ("fetch", "parse"):
        keys = list(SOURCES) if args.law == "all" else [args.law]
        return cmd_fetch(keys) if args.cmd == "fetch" else cmd_parse(keys)

    try:
        settings = Settings.from_env()
        if getattr(args, "reranker", None):
            settings = replace(settings, reranker=args.reranker)
        embedders = (getattr(args, "embedder", None) or settings.embedder).split(",")
        k = getattr(args, "k", None) or settings.top_k
        if args.cmd == "serve":
            return cmd_serve(args.host, args.port)
        if args.cmd == "index":
            return cmd_index(settings, embedders)
        if args.cmd == "search":
            return cmd_search(settings, embedders[0], args.strategy or settings.strategy, args.question, k)
        if args.cmd == "eval":
            strategies = (args.strategy or "dense,bm25,hybrid,hybrid+rerank").split(",")
            return cmd_eval(settings, embedders, strategies, k, args.reindex)
        return cmd_ask(settings, embedders[0], args.strategy or settings.strategy, args.question, k)
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # services not running or answering with an error
        hint = service_hint(exc)
        if hint is None:
            raise
        print(f"error: {hint} ({exc.__class__.__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

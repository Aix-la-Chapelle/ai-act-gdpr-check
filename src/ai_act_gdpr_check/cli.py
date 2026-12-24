"""Command line: aicheck fetch | parse | index | search | eval | ask | assess | assess-eval | support-eval | serve."""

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
USE_CASES = Path(__file__).resolve().parents[2] / "eval" / "use_cases.json"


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


def model_label(settings: Settings) -> str:
    """The model that will answer, as chosen by AICHECK_LLM (shown in output and file names)."""
    choice = os.environ.get("AICHECK_LLM", "ollama").strip().lower()
    if choice == "azure":
        return f"azure:{os.environ.get('AZURE_OPENAI_DEPLOYMENT', '?')}"
    if choice == "nvidia":
        thinking = os.environ.get("NVIDIA_THINKING", "").strip().lower()
        suffix = {"on": "+thinking", "off": "+no-thinking"}.get(thinking, "")
        return f"nvidia:{os.environ.get('NVIDIA_MODEL', '?')}{suffix}"
    return settings.ollama_model


def wait_for_model(settings: Settings) -> None:
    """Only the local model needs time to start; cloud models are checked by their first call."""
    if os.environ.get("AICHECK_LLM", "ollama").strip().lower() == "ollama":
        wait_for_ollama(settings.ollama_url)


def cmd_metrics(path: str | None) -> int:
    from .telemetry import summarise

    if not path or not Path(path).exists():
        print("No metrics yet. Set AICHECK_METRICS_FILE=out/metrics.jsonl and run ask, assess or assess-eval.",
              file=sys.stderr)
        return 1
    rows = summarise(path)
    print(f"{'operation':18} {'model':22} {'calls':>5} {'failed':>6} {'avg s':>6} {'max s':>6} "
          f"{'in tok':>8} {'out tok':>8} {'refused':>7} {'cit.fail':>8}")
    for r in rows:
        print(f"{r['operation']:18} {r['model']:22} {r['calls']:5} {r['failed']:6} {r['avg_seconds'] or 0:6} "
              f"{r['max_seconds'] or 0:6} {r['input_tokens']:8} {r['output_tokens']:8} {r['refused']:7} "
              f"{r['citation_check_failed']:8}")
    print("Only numbers are recorded: no questions, answers or descriptions.")
    return 0


def cmd_ask(settings: Settings, key: str, strategy: str, question: str, k: int) -> int:
    from .answer import ask_with
    from .llm import make_chat

    from .telemetry import TracedChat, record

    chat = TracedChat(make_chat(settings), "answer")
    t0 = time.perf_counter()
    hits = retriever(open_store(settings, key), strategy, settings.reranker).search(question, k)
    retrieval_s = time.perf_counter() - t0
    print(f"Retrieved {len(hits)} sources in {retrieval_s:.1f} s; asking {chat.name}"
          f"{' (on a laptop CPU this can take a minute or two)' if not chat.name.startswith(('azure:', 'nvidia:')) else ''}...\n")
    from .faithfulness import make_scorer

    try:
        scorer = make_scorer(settings.support_scorer, make_reranker)
    except Exception as exc:  # a reranker that cannot be loaded: figures are still checked
        print(f"(support scores off: {settings.support_scorer} not available, {exc.__class__.__name__})\n")
        scorer = None
    ans = ask_with(question, hits, chat, scorer)
    record(operation="answer_check", model=chat.name, refused=ans.refused, citations_ok=ans.citations_ok,
           support_flagged=ans.support_flagged)
    print(ans.text + "\n")
    if ans.refused:
        print("Refused: the sources do not answer the question.")
    elif ans.citations_ok:
        from .faithfulness import summary

        print("Citation check passed: the answer cites only sources it was given.")
        print(summary(ans.support))
        print("A flag asks the reviewer to look; no flag does not prove that a statement is right.")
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
    """A readable message for failures of the model service or Qdrant; None for anything else."""
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    if isinstance(exc, (ResponseHandlingException, UnexpectedResponse)):
        return "Qdrant is not reachable or returned an error; is it running? (sudo docker compose up -d)"
    choice = os.environ.get("AICHECK_LLM", "ollama").strip().lower()
    cloud = {"azure": "Azure OpenAI", "nvidia": "The NVIDIA API"}.get(choice)
    if cloud and isinstance(exc, httpx.HTTPStatusError):
        return f"{cloud} returned HTTP {exc.response.status_code}; check the model name and the key file"
    if cloud and isinstance(exc, httpx.TimeoutException):
        return f"{cloud} did not answer in time ({type(exc).__name__}); reasoning models can need several minutes"
    if cloud and isinstance(exc, httpx.HTTPError):
        return f"{cloud} is not reachable ({type(exc).__name__}); check your internet connection"
    if isinstance(exc, httpx.HTTPStatusError):
        return (f"Ollama returned HTTP {exc.response.status_code}; is the model pulled? "
                f"(sudo docker compose exec ollama ollama pull <model>)")
    if isinstance(exc, httpx.HTTPError):
        return "Ollama is not reachable; is it running? (sudo docker compose up -d)"
    return None


def assessment_store(settings: Settings):
    """The index: exact citations, and the Annex III search that cross-checks the model's area."""
    return open_store(settings, settings.embedder)


def make_extractor(settings: Settings, grounded: bool = True):
    """Replaced in tests; asks the local model otherwise. grounded=False is the plain form (for comparison)."""
    from .agent import chat_extractor, grounded_chat_extractor
    from .llm import make_chat

    from .telemetry import TracedChat

    make = grounded_chat_extractor if grounded else chat_extractor
    return make(TracedChat(make_chat(settings), "extract_grounded" if grounded else "extract_facts"))


def ask_person(question: dict) -> str:
    fact, text, suggested = question["fact"], question["question"], question.get("suggested")
    hint = {"role": "provider/deployer", "area": "area name or none"}.get(fact, "yes/no/unknown")
    if suggested is not None:
        hint += f"; the model suggests '{suggested}', press Enter to accept"
    extra = ""
    if question.get("evidence"):
        extra += f"\n    model's evidence: \"{question['evidence']}\""
    if question.get("hint"):
        extra += f"\n    {question['hint']}"
    raw = input(f"  {text}{extra}\n  [{hint}] > ").strip().lower()
    if raw == "":
        return "" if suggested is not None else "unknown"
    return {"y": "yes", "n": "no", "u": "unknown"}.get(raw, raw)


def wait_for_ollama(url: str, seconds: int = 60) -> None:
    """Right after 'docker compose up' Ollama needs a moment; wait instead of failing."""
    import httpx

    deadline = time.monotonic() + seconds
    while True:
        try:
            httpx.get(f"{url}/api/tags", timeout=3).raise_for_status()
            return
        except httpx.HTTPError:
            if time.monotonic() > deadline:
                raise
            time.sleep(2)


def cmd_assess(settings: Settings, description: str) -> int:
    import uuid

    from langgraph.types import Command

    from .agent import build, run_to_pause, to_json

    store = assessment_store(settings)
    graph = build(make_extractor(settings), store, area_check=True)
    thread = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    config = {"configurable": {"thread_id": thread}}
    wait_for_model(settings)
    print(f"Reading the description with {model_label(settings)}"
          f"{'' if model_label(settings).startswith(('azure:', 'nvidia:')) else ' (on a laptop CPU this can take a minute)'}...")
    step = run_to_pause(graph, thread, {"description": description, "model": model_label(settings)})
    while "pause" in step:
        pause = step["pause"]
        if "questions" in pause:
            print(f"\n{len(pause['questions'])} question(s). Confirm the model's suggestions or correct them; "
                  f"press Enter on a question without a suggestion for 'unknown':")
            resume = {q["fact"]: ask_person(q) for q in pause["questions"]}
        else:
            print("\n" + pause["report"])
            ok = input("Approve this draft as the reviewer? [y/N] > ").strip().lower() == "y"
            note = input("Reviewer note (optional) > ").strip()
            resume = {"approved": ok, "note": note}
        result = graph.invoke(Command(resume=resume), config)
        pending = result.get("__interrupt__")
        step = {"pause": pending[0].value} if pending else {"done": result}
    state = step["done"]
    out = Path("out") / "assessments"
    out.mkdir(parents=True, exist_ok=True)
    status = "APPROVED" if state["review"]["approved"] else "NOT APPROVED"
    report = state["report"].replace("(DRAFT for human review, not legal advice)",
                                     f"({status} by reviewer; not legal advice)")
    if state["review"]["note"]:
        report += f"\n**Reviewer note:** {state['review']['note']}\n"
    (out / f"{thread}.md").write_text(report, encoding="utf-8")
    (out / f"{thread}.json").write_text(to_json(state), encoding="utf-8")
    print(f"\n{status}. Saved: {out / (thread + '.md')} and .json (ignored by git)")
    return 0


def cmd_assess_eval(settings: Settings) -> int:
    from .assess_eval import end_to_end, load_cases, rules_only

    cases = load_cases(USE_CASES)
    rules = rules_only(cases)
    ok = sum(r["got"] == r["expected"] for r in rules)
    print(f"Rules with the correct facts: {ok} of {len(rules)} risk classes right")
    for r in rules:
        if r["got"] != r["expected"]:
            print(f"   RULES WRONG {r['id']}: expected {r['expected']}, got {r['got']}")
    from .assess_eval import cached

    wait_for_model(settings)
    store = assessment_store(settings)
    plain, grounded = cached(make_extractor(settings, grounded=False)), cached(make_extractor(settings))
    modes = [("plain_trusted", "plain form, trusted", plain, False, False),
             ("grounded_trusted", "grounded (quotes, asymmetry, area by search), trusted", grounded, False, True),
             ("grounded_confirmed", "grounded, every fact confirmed by a person", grounded, True, True)]
    results = {}
    for key, mode, extractor, confirm, area_check in modes:
        print(f"\nEnd to end with {model_label(settings)}, {mode} (a person answers from the case facts):")
        rows = end_to_end(cases, extractor, store, confirm=confirm, area_check=area_check, label=key)
        results[key] = rows
        print(f"{'case':5} {'expected':40} {'got':40} {'asked':>5} {'fixed':>5} {'wrong':>5}")
        for r in rows:
            mark = "" if r["got"] == r["expected"] else "  <- wrong"
            print(f"{r['id']:5} {r['expected']:40} {r['got']:40} {r['questions']:>5} {len(r['corrections']):>5} "
                  f"{len(r['facts_wrong']):>5}{mark}")
        n = len(rows)
        print(f"Risk class right: {sum(r['got'] == r['expected'] for r in rows)} of {n}. "
              f"Questions: {sum(r['questions'] for r in rows) / n:.1f} per case. "
              f"Corrections by the person: {sum(len(r['corrections']) for r in rows)}.")
    print()
    for key, mode, *_ in modes[:2]:
        rows = results[key]
        wrong: dict = {}
        for r in rows:
            for name in r["facts_wrong_unasked"]:
                wrong[name] = wrong.get(name, 0) + 1
        filled_wrong = sum(len(r["facts_wrong"]) for r in rows)
        print(f"{mode}: {filled_wrong} facts filled in wrongly, {filled_wrong - sum(wrong.values())} of them "
              f"asked and corrected; used without asking: {sum(wrong.values())} "
              f"({', '.join(f'{k} {v}x' for k, v in sorted(wrong.items(), key=lambda x: -x[1])) or 'none'}). "
              f"Reading one description: {sum(r['extract_seconds'] for r in rows) / len(rows):.1f} s.")
    out = Path("out") / "eval"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{datetime.now().strftime('%Y-%m-%d_%H%M')}_assess_{model_label(settings).replace(':', '-').replace('/', '-').replace('+', '-')}.json"
    path.write_text(json.dumps({"model": model_label(settings), "rules": rules, **results}, indent=2))
    print(f"details: {path}")
    return 0


def cmd_support_eval(scorers: list[str]) -> int:
    """Measure the support check (faithfulness.py) on eval/faithfulness_cases.json; needs `aicheck parse` only."""
    from .faithfulness import KINDS, THRESHOLDS, evaluate, make_scorer, rescore, tally

    chunks = {}
    for path in sorted((data_dir() / "processed").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                chunks[c["id"]] = c
    if not chunks:
        print(f"No parsed texts in {data_dir() / 'processed'}. Run: aicheck fetch && aicheck parse", file=sys.stderr)
        return 1
    cases = json.loads(Path("eval/faithfulness_cases.json").read_text(encoding="utf-8"))["cases"]
    labels = {k: v for k, v in (("supported", "false alarms on correct statements"),
                                ("changed_figure", "changed figures caught"),
                                ("wrong_source", "wrong source numbers caught"),
                                ("unsupported_claim", "claims the source does not make caught"))}
    counts = ", ".join(f"{sum(c['kind'] == k for c in cases)} {k}" for k in KINDS)
    print(f"{len(cases)} statements ({counts})\n")
    results = {}
    for key in ["off", *scorers]:
        try:
            scorer = make_scorer(key, make_reranker)
        except Exception as exc:
            print(f"{key}: not available ({exc.__class__.__name__}: {exc})\n", file=sys.stderr)
            continue
        t0 = time.perf_counter()
        rows = evaluate(cases, chunks, scorer)
        seconds = (time.perf_counter() - t0) / len(cases)
        name = "figures only" if key == "off" else f"figures + {key} {THRESHOLDS.get(key, (0.0, 2.0))}"
        print(f"{name}: {seconds:.3f} s per statement")
        for kind, (hit, n) in tally(rows).items():
            print(f"  {labels[kind]}: {hit} of {n}")
        sweep = []
        if scorer is not None:
            scores = [s for r in rows for s in r["scores"]]
            lo, hi = min(scores), max(scores)
            mins = [round(lo + (hi - lo) * i / 8, 2) for i in range(9)]
            spread = hi - lo
            margins = [round(spread * f, 2) for f in (0.05, 0.1, 0.2, 0.3)]
            print("  other thresholds (min support, margin): false alarms | caught of "
                  f"{sum(r['label'] == 'unsupported' for r in rows)}")
            for m in mins:
                for g in margins:
                    t = tally(rows, rescore(rows, m, g))
                    caught = sum(t[k][0] for k in KINDS if k != "supported")
                    sweep.append({"min_support": m, "margin": g, "false_alarms": t["supported"][0], "caught": caught})
            best = sorted(sweep, key=lambda x: (x["false_alarms"], -x["caught"]))[:5]
            for b in best:
                print(f"    ({b['min_support']}, {b['margin']}): {b['false_alarms']} | {b['caught']}")
        print()
        results[key] = {"seconds_per_statement": round(seconds, 4), "tally": tally(rows), "rows": rows,
                        "sweep": sweep}
    out = Path("out") / "eval"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{datetime.now().strftime('%Y-%m-%d_%H%M')}_support.json"
    path.write_text(json.dumps(results, indent=2))
    print("Thresholds chosen on these same statements fit them better than they will fit new answers.")
    print(f"details: {path}")
    return 0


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
    p = sub.add_parser("assess", help="check an AI use case step by step (agent with questions and review)")
    p.add_argument("description", help="the use case in a few sentences; invented or anonymised")
    sub.add_parser("assess-eval", help="measure the agent on eval/use_cases.json")
    p = sub.add_parser("support-eval", help="measure the support check on eval/faithfulness_cases.json")
    p.add_argument("--scorer", default="coverage,minilm-l6", help="coverage and/or reranker keys, comma-separated")
    p = sub.add_parser("metrics", help="summarise the recorded model calls (AICHECK_METRICS_FILE)")
    p.add_argument("--file", default=None)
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

    from .telemetry import setup as setup_telemetry

    setup_telemetry()
    if args.cmd == "metrics":
        return cmd_metrics(args.file or os.environ.get("AICHECK_METRICS_FILE"))
    if args.cmd == "support-eval":
        return cmd_support_eval(args.scorer.split(","))
    if args.cmd in ("fetch", "parse"):
        keys = list(SOURCES) if args.law == "all" else [args.law]
        return cmd_fetch(keys) if args.cmd == "fetch" else cmd_parse(keys)

    try:
        settings = Settings.from_env()
        if getattr(args, "reranker", None):
            settings = replace(settings, reranker=args.reranker)
        embedders = (getattr(args, "embedder", None) or settings.embedder).split(",")
        k = getattr(args, "k", None) or settings.top_k
        if args.cmd == "assess":
            return cmd_assess(settings, args.description)
        if args.cmd == "assess-eval":
            return cmd_assess_eval(settings)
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

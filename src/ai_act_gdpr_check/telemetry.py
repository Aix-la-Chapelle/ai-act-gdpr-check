"""What every model call cost and how it went, without the content.

Each call to a chat model is recorded with its model, duration, token counts and outcome
(for answers: refused or not, citation check passed or not). Questions, answers, descriptions and
prompts are never recorded, so the records are safe to keep and to share.

Two outputs, both optional:
- AICHECK_METRICS_FILE=out/metrics.jsonl appends one JSON line per call; `aicheck metrics` summarises it.
- If OpenTelemetry is installed (pip install -e ".[otel]"), each call is also a span with the GenAI
  semantic-convention attributes (gen_ai.request.model, gen_ai.usage.input_tokens, ...), so any
  OpenTelemetry backend can collect it, for example Azure Monitor / Application Insights.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

try:  # optional
    from opentelemetry import trace as _otel
    _tracer = _otel.get_tracer("ai_act_gdpr_check")
except ImportError:  # pragma: no cover - depends on the environment
    _tracer = None

ALLOWED = {"operation", "model", "provider", "seconds", "input_tokens", "output_tokens", "ok", "refused",
           "citations_ok", "support_flagged", "error"}


def setup() -> str | None:
    """Send spans somewhere, if asked to and if OpenTelemetry is installed; returns where, or None.
    APPLICATIONINSIGHTS_CONNECTION_STRING (read from a file named in APPLICATIONINSIGHTS_CONNECTION_STRING_FILE)
    sends them to Azure Monitor; AICHECK_OTEL_CONSOLE=1 prints them, to check what would be sent."""
    if _tracer is None:
        return None
    conn_file = os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING_FILE")
    if conn_file:
        from .llm import read_key_file
        try:
            from azure.monitor.opentelemetry import configure_azure_monitor
        except ImportError:
            return None
        configure_azure_monitor(connection_string=read_key_file(conn_file, "APPLICATIONINSIGHTS_CONNECTION_STRING_FILE"))
        return "azure-monitor"
    if os.environ.get("AICHECK_OTEL_CONSOLE") == "1":
        try:
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
        except ImportError:
            return None
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        _otel.set_tracer_provider(provider)
        return "console"
    return None


def record(**fields) -> None:
    """Append one record; only known, content-free fields are kept."""
    path = os.environ.get("AICHECK_METRICS_FILE")
    if not path:
        return
    row = {k: v for k, v in fields.items() if k in ALLOWED}
    row["time"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


@dataclass
class TracedChat:
    """Wraps any chat model (llm.py) and records each call."""
    inner: object
    operation: str = "chat"

    @property
    def name(self) -> str:
        return self.inner.name

    def chat(self, system: str, user: str, schema: dict | None = None):
        provider = ("azure_openai" if self.name.startswith("azure:")
                    else "nvidia" if self.name.startswith("nvidia:") else "ollama")
        span = _tracer.start_span(f"{self.operation} {self.name}") if _tracer else None
        t0 = time.perf_counter()
        try:
            reply = self.inner.chat(system, user, schema)
        except Exception as exc:
            seconds = round(time.perf_counter() - t0, 2)
            record(operation=self.operation, model=self.name, provider=provider, seconds=seconds, ok=False,
                   error=type(exc).__name__)
            if span:
                span.set_attribute("error.type", type(exc).__name__)
                span.end()
            raise
        seconds = round(time.perf_counter() - t0, 2)
        record(operation=self.operation, model=self.name, provider=provider, seconds=seconds, ok=True,
               input_tokens=reply.stats.get("prompt_tokens"), output_tokens=reply.stats.get("answer_tokens"))
        if span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.system", provider)
            span.set_attribute("gen_ai.request.model", self.name)
            span.set_attribute("gen_ai.request.temperature", 0)
            for key, attr in (("prompt_tokens", "gen_ai.usage.input_tokens"),
                              ("answer_tokens", "gen_ai.usage.output_tokens")):
                if reply.stats.get(key) is not None:
                    span.set_attribute(attr, reply.stats[key])
            span.end()
        return reply


def summarise(path: str | Path) -> list[dict]:
    """Per operation and model: calls, failures, average and slowest seconds, tokens, answer outcomes."""
    groups: dict = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            groups[(row.get("operation", "?"), row.get("model", "?"))].append(row)
    out = []
    for (op, model), rows in sorted(groups.items()):
        secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
        answers = [r for r in rows if "citations_ok" in r]
        out.append({
            "operation": op, "model": model, "calls": len(rows),
            "failed": sum(1 for r in rows if r.get("ok") is False),
            "avg_seconds": round(sum(secs) / len(secs), 1) if secs else None,
            "max_seconds": max(secs) if secs else None,
            "input_tokens": sum(r.get("input_tokens") or 0 for r in rows),
            "output_tokens": sum(r.get("output_tokens") or 0 for r in rows),
            "refused": sum(1 for r in answers if r.get("refused")),
            "citation_check_failed": sum(1 for r in answers if not r.get("refused") and not r["citations_ok"]),
        })
    return out

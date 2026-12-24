"""HTTP API: the same search and cited answers as the CLI, for other systems to call.

Security defaults:
- the server listens on 127.0.0.1 unless told otherwise;
- if AICHECK_API_KEY_FILE is set, every request except /health needs the header X-API-Key;
- questions and answers are not logged.
"""

from __future__ import annotations

import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .errors import ConfigError, SetupError
from .service import Service

NOTICE = "Draft for human review, not legal advice."


class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    number: int
    id: str
    citation: str
    title: str
    score: float
    url: str
    text: str


class SearchResponse(BaseModel):
    sources: list[Source]


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations_ok: bool = Field(description="Cites only sources it was given; does not check that they support the claim")
    cited: list[int]
    invalid_citations: list[int]
    sources: list[Source]
    stats: dict
    support: list[dict] = Field(default_factory=list, description=(
        "Per sentence: does the cited source support it? Figures (dates, amounts, Article references) are always "
        "checked; support with AICHECK_SUPPORT_SCORER (default: word coverage). A flag asks for review; no flag is no proof"))
    notice: str = NOTICE


def read_api_key(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path).expanduser()
    try:
        key = p.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError(f"AICHECK_API_KEY_FILE cannot be read: {p}") from exc
    if len(key) < 16:
        raise ConfigError("the API key must be at least 16 characters long")
    return key


def sources(hits) -> list[Source]:
    return [Source(number=i, id=h.chunk["id"], citation=h.chunk["citation"], title=h.chunk["title"],
                   score=round(h.score, 4), url=h.chunk["url"], text=h.chunk["text"])
            for i, h in enumerate(hits, start=1)]


def create_app(make_service: Callable[[], Service], api_key: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = make_service()  # loads the embedding model once
        yield
        app.state.service.close()

    app = FastAPI(title="ai-act-gdpr-check", version=__version__, lifespan=lifespan,
                  description="Cited answers about the EU AI Act and the GDPR. " + NOTICE)

    def check_key(x_api_key: str | None = Header(default=None)) -> None:
        if api_key is not None and not (x_api_key and secrets.compare_digest(x_api_key, api_key)):
            raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")

    def service(request: Request) -> Service:
        return request.app.state.service

    @app.exception_handler(SetupError)
    async def setup_error(request: Request, exc: SetupError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/health")
    def health(svc: Service = Depends(service)) -> dict:
        status = svc.health()
        status["version"] = __version__
        status["ok"] = status["qdrant"] and status["chunks"] > 0 and status["ollama"]
        return status

    @app.post("/search", response_model=SearchResponse, dependencies=[Depends(check_key)])
    def search(req: SearchRequest, svc: Service = Depends(service)) -> SearchResponse:
        return SearchResponse(sources=sources(svc.search(req.question, req.k)))

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(check_key)])
    def ask(req: SearchRequest, svc: Service = Depends(service)) -> AskResponse:
        try:
            ans = svc.ask(req.question, req.k)
        except SetupError:
            raise
        except Exception as exc:  # Ollama or Qdrant down: say so, without internals
            from .cli import service_hint

            hint = service_hint(exc)
            if hint is None:
                raise
            raise HTTPException(status_code=503, detail=hint) from None
        return AskResponse(answer=ans.text, refused=ans.refused, citations_ok=ans.citations_ok,
                           cited=ans.cited, invalid_citations=ans.invalid, sources=sources(ans.hits),
                           stats=ans.stats, support=[c.to_dict() for c in ans.support])

    return app


def app_from_env() -> FastAPI:
    """The app as `aicheck serve` and the container run it, configured from the environment."""
    from .cli import make_reranker, open_store
    from .config import Settings
    from .retrieve import Retriever

    settings = Settings.from_env()
    key = read_api_key(os.environ.get("AICHECK_API_KEY_FILE"))

    def make() -> Service:
        store = open_store(settings, settings.embedder)
        rr = make_reranker(settings.reranker) if settings.strategy.endswith("+rerank") else None
        return Service(settings, store, Retriever(store, settings.strategy, rr))

    return create_app(make, key)

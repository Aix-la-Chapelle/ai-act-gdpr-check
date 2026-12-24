"""Settings from the environment, with an optional .env file in the working directory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .errors import ConfigError

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=value lines; variables already set in the environment win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def check_service_url(url: str, name: str, extra_http_hosts: frozenset[str] = frozenset()) -> str:
    """Plain http only to this computer, or to hosts named in AICHECK_ALLOW_HTTP_HOSTS (for example
    the service names inside one Docker Compose network); anything else must be https."""
    parsed = urlparse(url)
    if parsed.scheme == "https" and parsed.hostname:
        return url.rstrip("/")
    if parsed.scheme == "http" and (parsed.hostname in LOCAL_HOSTS or parsed.hostname in extra_http_hosts):
        return url.rstrip("/")
    raise ConfigError(f"{name} must be http://127.0.0.1 (local) or https://...; got {url!r}")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    ollama_url: str
    ollama_model: str
    qdrant_url: str
    embedder: str
    strategy: str
    reranker: str
    top_k: int
    support_scorer: str = "coverage"  # coverage, off, or a reranker key (faithfulness.py)

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        e = os.environ.get
        qdrant = e("QDRANT_URL", "http://127.0.0.1:6333")
        allowed = frozenset(h.strip() for h in e("AICHECK_ALLOW_HTTP_HOSTS", "").split(",") if h.strip())
        try:
            top_k = int(e("AICHECK_TOP_K", "4"))
        except ValueError:
            raise ConfigError(f"AICHECK_TOP_K must be a whole number; got {e('AICHECK_TOP_K')!r}") from None
        return cls(
            data_dir=Path(e("AICHECK_DATA_DIR", "data")),
            ollama_url=check_service_url(e("OLLAMA_URL", "http://127.0.0.1:11434"), "OLLAMA_URL", allowed),
            ollama_model=e("OLLAMA_MODEL", "llama3.2:3b"),
            qdrant_url=qdrant if qdrant == ":memory:" else check_service_url(qdrant, "QDRANT_URL", allowed),
            embedder=e("AICHECK_EMBEDDER", "arctic-s"),
            strategy=e("AICHECK_STRATEGY", "hybrid"),
            reranker=e("AICHECK_RERANKER", "minilm-l6"),
            top_k=top_k,
            support_scorer=e("AICHECK_SUPPORT_SCORER", "coverage"),
        )

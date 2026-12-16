import httpx
import pytest


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """Tests never reach EUR-Lex or any other host; downloads are mocked."""

    def refuse(self, request):
        raise RuntimeError(f"real network access in a test: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)

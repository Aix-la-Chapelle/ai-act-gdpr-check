import json

import httpx
import pytest

from ai_act_gdpr_check.fetch import USER_AGENT, FetchError, fetch
from ai_act_gdpr_check.sources import SOURCES

SRC = SOURCES["gdpr"]
GOOD = "<html><p>HAVE ADOPTED THIS REGULATION:</p><p>Article 1</p></html>"


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True,
                        headers={"User-Agent": USER_AGENT})


def test_saves_page_and_records_hash(tmp_path):
    seen = {}

    def handler(req):
        seen["ua"] = req.headers["user-agent"]
        return httpx.Response(200, text=GOOD)

    path = fetch(SRC, tmp_path, client(handler))
    assert path.read_text() == GOOD
    assert not list(tmp_path.glob("*.part"))
    entry = json.loads((tmp_path / "manifest.json").read_text())["gdpr"]
    assert entry["celex"] == "32016R0679" and len(entry["sha256"]) == 64
    assert "Aix-la-Chapelle" in seen["ua"]  # the project, nothing about the person running it


def test_browser_check_page_is_not_saved(tmp_path):
    page = "<html>Please enable JavaScript to continue</html>"
    with pytest.raises(FetchError, match="Copy it from a browser"):
        fetch(SRC, tmp_path, client(lambda req: httpx.Response(202, text=page)))
    assert not (tmp_path / "gdpr.html").exists()


def test_redirect_away_from_europa_is_refused(tmp_path):
    def handler(req):
        if req.url.host == "eur-lex.europa.eu":
            return httpx.Response(302, headers={"location": "https://example.com/x"})
        return httpx.Response(200, text=GOOD)

    with pytest.raises(FetchError, match="redirected away"):
        fetch(SRC, tmp_path, client(handler))
    assert not (tmp_path / "gdpr.html").exists()


def test_network_error_is_reported(tmp_path):
    def handler(req):
        raise httpx.ConnectError("no network")

    with pytest.raises(FetchError, match="download failed"):
        fetch(SRC, tmp_path, client(handler))

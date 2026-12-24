"""Azure OpenAI and Ollama behind one interface; every call here is mocked, no network."""

import json
import os

import httpx
import pytest

from ai_act_gdpr_check.agent import chat_extractor, grounded_chat_extractor
from ai_act_gdpr_check.answer import ask_with
from ai_act_gdpr_check.config import Settings
from ai_act_gdpr_check.errors import ConfigError
from ai_act_gdpr_check.llm import AzureChat, OllamaChat, make_chat, read_key_file

KEY = "test-key-0123456789abcdef"


def azure(handler) -> AzureChat:
    return AzureChat("https://example-eu.openai.azure.com", "gpt-4o-mini", KEY,
                     client=httpx.Client(transport=httpx.MockTransport(handler)))


def azure_reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}],
                                     "usage": {"prompt_tokens": 120, "completion_tokens": 30}})


def test_azure_request_shape():
    seen = {}

    def handler(req):
        seen["url"], seen["key"], seen["body"] = str(req.url), req.headers["api-key"], json.loads(req.content)
        return azure_reply('{"role": "deployer"}')

    reply = azure(handler).chat("system text", "user text", {"type": "object"})
    assert seen["url"] == ("https://example-eu.openai.azure.com/openai/deployments/gpt-4o-mini/chat/completions"
                           "?api-version=2024-10-21")
    assert seen["key"] == KEY
    assert seen["body"]["temperature"] == 0
    assert seen["body"]["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]
    assert reply.text == '{"role": "deployer"}' and reply.stats["prompt_tokens"] == 120


def test_azure_without_schema_sends_no_response_format():
    def handler(req):
        assert "response_format" not in json.loads(req.content)
        return azure_reply("NO SOURCE FOUND")

    assert azure(handler).chat("s", "u").text == "NO SOURCE FOUND"


def test_azure_error_never_contains_the_key():
    def handler(req):
        return httpx.Response(400, json={"error": {"code": "content_filter"}})

    with pytest.raises(httpx.HTTPStatusError) as err:
        azure(handler).chat("s", "u")
    assert KEY not in str(err.value) and "400" in str(err.value)


def test_extractors_work_with_azure():
    def handler(req):
        body = json.loads(req.content)
        if "evidence" in json.dumps(body["response_format"]):
            return azure_reply(json.dumps({"profiling": {"value": "yes", "evidence": "ranks every applicant"}}))
        return azure_reply('{"role": "deployer", "area": "employment"}')

    chat = azure(handler)
    assert chat_extractor(chat)("HR ranks every applicant.").area == "employment"
    assert grounded_chat_extractor(chat)("HR ranks every applicant.").facts.profiling == "yes"


def test_answer_with_any_model_and_no_call_without_sources():
    calls = []

    def handler(req):
        calls.append(req)
        return azure_reply("Yes, it is high-risk [1].")

    chat = azure(handler)
    assert ask_with("q", [], chat).refused and not calls


def test_key_file_must_be_private(tmp_path):
    f = tmp_path / "azure.key"
    f.write_text(KEY)
    os.chmod(f, 0o644)
    with pytest.raises(ConfigError, match="chmod 600"):
        read_key_file(str(f), "AZURE_OPENAI_API_KEY_FILE")
    os.chmod(f, 0o600)
    assert read_key_file(str(f), "AZURE_OPENAI_API_KEY_FILE") == KEY


def test_make_chat_choice_and_https_only(monkeypatch, tmp_path):
    settings = Settings.from_env()
    monkeypatch.delenv("AICHECK_LLM", raising=False)
    assert isinstance(make_chat(settings), OllamaChat)
    f = tmp_path / "k"
    f.write_text(KEY)
    os.chmod(f, 0o600)
    monkeypatch.setenv("AICHECK_LLM", "azure")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY_FILE", str(f))
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "http://example.openai.azure.com")
    with pytest.raises(ConfigError, match="https"):
        make_chat(settings)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    chat = make_chat(settings)
    assert isinstance(chat, AzureChat) and chat.name == "azure:gpt-4o-mini" and KEY not in repr(chat)
    monkeypatch.setenv("AICHECK_LLM", "something")
    with pytest.raises(ConfigError):
        make_chat(settings)


# ---- telemetry ----

from ai_act_gdpr_check import cli  # noqa: E402
from ai_act_gdpr_check.telemetry import TracedChat, record, summarise  # noqa: E402


def test_traced_calls_record_numbers_never_content(monkeypatch, tmp_path):
    f = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("AICHECK_METRICS_FILE", str(f))
    chat = TracedChat(azure(lambda req: azure_reply("SECRET ANSWER [1]")), "answer")
    chat.chat("SECRET SYSTEM", "SECRET QUESTION")
    record(operation="answer_check", model=chat.name, refused=False, citations_ok=True, question="SECRET")
    failing = TracedChat(azure(lambda req: httpx.Response(500, json={})), "answer")
    with pytest.raises(httpx.HTTPStatusError):
        failing.chat("s", "u")
    text = f.read_text()
    assert "SECRET" not in text and KEY not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows[0]["input_tokens"] == 120 and rows[0]["provider"] == "azure_openai" and rows[0]["ok"] is True
    assert rows[2]["ok"] is False and rows[2]["error"] == "HTTPStatusError"
    summary = {(r["operation"], r["model"]): r for r in summarise(f)}
    assert summary[("answer", "azure:gpt-4o-mini")]["calls"] == 2
    assert summary[("answer", "azure:gpt-4o-mini")]["failed"] == 1
    assert summary[("answer_check", "azure:gpt-4o-mini")]["citation_check_failed"] == 0


def test_no_metrics_file_means_nothing_is_written(monkeypatch, tmp_path):
    monkeypatch.delenv("AICHECK_METRICS_FILE", raising=False)
    monkeypatch.chdir(tmp_path)
    TracedChat(azure(lambda req: azure_reply("x")), "answer").chat("s", "u")
    assert list(tmp_path.iterdir()) == []


def test_metrics_command(monkeypatch, tmp_path, capsys):
    f = tmp_path / "m.jsonl"
    assert cli.main(["metrics", "--file", str(f)]) == 1
    monkeypatch.setenv("AICHECK_METRICS_FILE", str(f))
    record(operation="extract_grounded", model="llama3.2:3b", seconds=46.0, ok=True, input_tokens=900,
           output_tokens=300)
    assert cli.main(["metrics"]) == 0
    assert "extract_grounded" in capsys.readouterr().out


# ---------- NVIDIA hosted models ----------

from ai_act_gdpr_check.llm import NVIDIA_ENDPOINT, NvidiaChat  # noqa: E402


def nvidia(handler) -> NvidiaChat:
    return NvidiaChat("nvidia/example-model", KEY, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_nvidia_request_shape():
    seen = {}

    def handler(req):
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers["authorization"], json.loads(req.content)
        return azure_reply('{"role": "provider"}')

    reply = nvidia(handler).chat("system text", "user text", {"type": "object"})
    assert seen["url"] == f"{NVIDIA_ENDPOINT}/chat/completions"
    assert NVIDIA_ENDPOINT.startswith("https://")
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["body"]["model"] == "nvidia/example-model" and seen["body"]["temperature"] == 0
    assert seen["body"]["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert reply.text == '{"role": "provider"}' and reply.stats["answer_tokens"] == 30


def test_nvidia_falls_back_to_guided_json_once():
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        if "response_format" in bodies[-1]:
            return httpx.Response(400, json={"detail": "response_format not supported"})
        return azure_reply('{"role": "deployer"}')

    assert nvidia(handler).chat("s", "u", {"type": "object"}).text == '{"role": "deployer"}'
    assert len(bodies) == 2 and bodies[1]["nvext"] == {"guided_json": {"type": "object"}}


def test_nvidia_without_schema_and_errors_never_contain_the_key():
    def handler(req):
        assert "response_format" not in json.loads(req.content)
        return httpx.Response(401, json={"detail": "unauthorized"})

    with pytest.raises(httpx.HTTPStatusError) as err:
        nvidia(handler).chat("s", "u")
    assert KEY not in str(err.value) and "401" in str(err.value)
    assert KEY not in repr(nvidia(lambda r: azure_reply("x")))


def test_make_chat_nvidia_needs_model_and_private_key_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AICHECK_LLM", "nvidia")
    monkeypatch.delenv("NVIDIA_MODEL", raising=False)
    with pytest.raises(ConfigError, match="NVIDIA_MODEL"):
        make_chat(None)
    key = tmp_path / "nvidia.key"
    key.write_text(KEY)
    key.chmod(0o644)
    monkeypatch.setenv("NVIDIA_MODEL", "nvidia/example-model")
    monkeypatch.setenv("NVIDIA_API_KEY_FILE", str(key))
    with pytest.raises(ConfigError, match="chmod 600"):
        make_chat(None)
    key.chmod(0o600)
    chat = make_chat(None)
    assert isinstance(chat, NvidiaChat) and chat.name == "nvidia:nvidia/example-model"


def test_nvidia_thinking_switch(tmp_path, monkeypatch):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return azure_reply("{}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    NvidiaChat("nvidia/m", KEY, client=client).chat("s", "u")
    NvidiaChat("nvidia/m", KEY, client=client, thinking=False).chat("s", "u")
    assert "chat_template_kwargs" not in seen[0]
    assert seen[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert NvidiaChat("nvidia/m", KEY, thinking=False).name == "nvidia:nvidia/m+no-thinking"

    key = tmp_path / "k"
    key.write_text(KEY)
    key.chmod(0o600)
    monkeypatch.setenv("AICHECK_LLM", "nvidia")
    monkeypatch.setenv("NVIDIA_MODEL", "nvidia/m")
    monkeypatch.setenv("NVIDIA_API_KEY_FILE", str(key))
    monkeypatch.setenv("NVIDIA_THINKING", "off")
    assert make_chat(None).thinking is False
    monkeypatch.setenv("NVIDIA_THINKING", "maybe")
    with pytest.raises(ConfigError, match="NVIDIA_THINKING"):
        make_chat(None)

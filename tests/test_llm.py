"""All provider responses are synthetic. No Ollama service or API key needed."""

import json
from unittest.mock import Mock

import pytest
import requests

from gearsignal import llm
from gearsignal.schema import THEMES


@pytest.fixture
def files(tmp_path):
    source = tmp_path / "inputs.jsonl"
    with source.open("w", encoding="utf-8") as f:
        for i in range(3):
            row = {
                "review_id": f"private-id-{i}",
                "title": "Random double clicks",
                "text": "The mouse keeps firing twice on a single click.",
                "product_type": "mouse",
            }
            f.write(json.dumps(row) + "\n")
    return source, tmp_path / "predictions.jsonl"


@pytest.fixture
def post(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    mock = Mock()
    monkeypatch.setattr(requests.Session, "post", mock)
    return mock


def response(body):
    return Mock(status_code=200, json=Mock(return_value=body))


def qwen():
    return response({
        "done": True,
        "done_reason": "stop",
        "message": {"content": '{"themes":["sensor_clicks"]}'},
        "prompt_eval_count": 200,
        "eval_count": 10,
    })


def gemini(raw='{"themes":["sensor_clicks"]}'):
    return response({
        "candidates": [{
            "content": {"parts": [{"text": raw}]},
            "finishReason": "STOP",
        }],
        "usageMetadata": {
            "promptTokenCount": 120,
            "cachedContentTokenCount": 20,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 5,
        },
    })


def test_qwen_resume_and_privacy(post, files, monkeypatch):
    source, output = files
    post.return_value = qwen()
    llm.run("qwen", source, output, limit=1)
    metrics = llm.run("qwen", source, output, limit=3)
    assert post.call_count == 3
    assert post.call_args.args[0] == "http://127.0.0.1:11434/api/chat"
    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "qwen3:4b"
    assert payload["think"] is False and payload["stream"] is False
    assert payload["format"]["properties"]["themes"]["items"]["enum"] == list(THEMES)
    assert "private-id" not in json.dumps(payload)
    assert "Random double clicks" not in output.read_text()
    assert metrics == json.loads(output.with_suffix(".metrics.json").read_text())
    assert (metrics["count"], metrics["input_tokens"], metrics["output_tokens"]) == (3, 600, 30)
    assert metrics["cost_per_10000_usd"] is None
    assert metrics["reviews_per_minute"] > 0
    assert llm.run("qwen", source, output, limit=3) == metrics
    with pytest.raises(ValueError, match="exceed"):
        llm.run("qwen", source, output, limit=1)
    monkeypatch.setattr(llm, "SYSTEM", "A different prompt")
    with pytest.raises(ValueError, match="Resume mismatch"):
        llm.run("qwen", source, output, limit=3)
    assert post.call_count == 3


def test_gemini_cap_key_and_usage(post, files, monkeypatch):
    with pytest.raises(ValueError, match="capped"):
        llm.run("gemini", *files, limit=501)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        llm.run("gemini", *files, limit=1)
    post.assert_not_called()
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    post.return_value = gemini()
    metrics = llm.run("gemini", *files, limit=1)
    assert metrics["cost_per_10000_usd"] == pytest.approx(
        (100 * 0.30 + 20 * 0.03 + 15 * 2.50) / 100
    )
    assert metrics["input_tokens"] == 120 and metrics["output_tokens"] == 15
    assert post.call_args.kwargs["headers"] == {"x-goog-api-key": "dummy"}
    assert "private-id" not in json.dumps(post.call_args.kwargs["json"])
    assert post.call_args.kwargs["allow_redirects"] is False
    assert "dummy" not in files[1].read_text()


@pytest.mark.parametrize("bad", [
    "not JSON",
    '{"themes":[]}',
    '{"themes":["secret_new_label"]}',
    '{"themes":["no_complaint","software"]}',
    '{"themes":["software","software"]}',
    '{"themes":["software"],"extra":42}',
])
def test_reject_bad_labels_and_count_failed_tokens_on_resume(post, files, monkeypatch, bad):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    post.side_effect = [gemini(bad), gemini()]
    with pytest.raises(RuntimeError, match="failed"):
        llm.run("gemini", *files, limit=1)
    assert files[1].read_text() == ""
    errors = files[1].with_suffix(".failures.jsonl").read_text()
    assert bad not in errors and "secret_new_label" not in errors
    metrics = llm.run("gemini", *files, limit=1)
    assert metrics["count"] == 1 and metrics["failures"] == 1
    assert metrics["input_tokens"] == 240 and metrics["output_tokens"] == 30


def test_http_failure_stops_and_preserves_prefix(post, files):
    post.side_effect = [qwen(), Mock(status_code=429), qwen(), qwen()]
    with pytest.raises(RuntimeError, match="HTTP 429"):
        llm.run("qwen", *files, limit=3)
    assert post.call_count == 2
    metrics = llm.run("qwen", *files, limit=3)
    assert post.call_count == 4
    assert metrics["count"] == 3 and metrics["unmetered_failures"] == 1


def test_local_invalid_output_gets_one_fixed_retry(post, files):
    bad = qwen()
    bad.json.return_value["message"]["content"] = '{"themes":["software","no_complaint"]}'
    repaired = qwen()
    repaired.json.return_value["message"]["content"] = json.dumps(
        {k: k == "software" for k in THEMES if k != "no_complaint"})
    post.side_effect = [bad, repaired, bad, bad, qwen()]
    metrics = llm.run("qwen", *files, limit=1)
    assert metrics["validation_retries"] == 1
    assert metrics["input_tokens"] == 400 and metrics["output_tokens"] == 20
    assert post.call_args.kwargs["json"]["messages"][0]["content"] == llm.RETRY
    assert json.loads(files[1].read_text())["themes"] == ["software"]
    with pytest.raises(RuntimeError, match="ValidationError"):
        llm.run("qwen", *files, limit=2)
    assert post.call_count == 4
    metrics = llm.run("qwen", *files, limit=2)
    assert metrics["input_tokens"] == 1000 and metrics["count"] == 2
    assert metrics["validation_retries"] == 2


def test_gemini_default_rate_limiter_counts_wait(post, files, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    post.return_value = gemini()
    elapsed = []
    monkeypatch.setattr(llm.time, "sleep", elapsed.append)
    monkeypatch.setattr(llm.time, "perf_counter", lambda: sum(elapsed))
    metrics = llm.run("gemini", *files, limit=3)
    assert sum(elapsed) == 10
    assert metrics["elapsed_seconds"] == 10


def test_changed_source_blocked_on_resume(post, files):
    post.return_value = qwen()
    llm.run("qwen", *files, limit=1)
    files[0].write_text(files[0].read_text().replace("twice", "three times"))
    with pytest.raises(ValueError, match="Resume mismatch"):
        llm.run("qwen", *files, limit=2)
    assert post.call_count == 1

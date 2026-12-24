"""Tiny offline integration benchmark. None of its generated scores leave tmp_path."""

import json

import duckdb
import pytest

from gearsignal import llm
from gearsignal.experiment import Experiment, save
from gearsignal.sampling import sample


def test_offline_run_and_freeze(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    with duckdb.connect() as db:
        db.execute("""COPY (
            SELECT i::VARCHAR AS review_id, 'Title' AS title, 'Corsair' AS brand,
                   IF(i%2=0, 'these keys hurt my hands', 'great device') AS text,
                   'keyboard' AS product_type, 1+i%5 AS rating, 2020 AS year
            FROM range(400) AS t(i)
        ) TO ? (FORMAT PARQUET)""", [str(root / "reviews.parquet")])
    save(root / "counts.json", {"english": 400})
    sample(root)
    exp = Experiment(root, tmp_path / "runs", tmp_path / "site")
    exp.references.mkdir()
    for split in ("dev", "test"):
        source = exp.source(split)
        with (exp.references / source.name).open("w", encoding="utf-8") as f:
            for line in source.read_text().splitlines():
                row = json.loads(line)
                labels = ["comfort"] if "hurt" in row["text"] else ["no_complaint"]
                f.write(json.dumps({"review_id": row["review_id"], "themes": labels}) + "\n")

    def fake_request(session, provider, message, retry):
        labels = ["comfort"] if "hurt" in message else ["no_complaint"]
        return {"prompt_eval_count": 5, "eval_count": 7, "done": True, "done_reason": "stop",
                "message": {"content": json.dumps({"themes": labels})}}

    monkeypatch.setattr(llm, "_request", fake_request)
    with pytest.raises(ValueError):
        exp.tag("gemini", "train")
    for split in ("dev", "train", "test"):
        exp.tag("qwen", split)
    assert exp.fit()["count"] == 100
    page = exp.publish(trends=True)
    assert page["results"]["qwen"]["micro_f1"] == 1
    assert page["results"]["student"]["micro_f1"] == 1
    assert page["groups"][0]["n"] == 400
    assert "hurt my hands" not in (exp.docs / "data.js").read_text()
    def no_further_calls(*args):
        pytest.fail("Reused Qwen predictions should require no new requests")
    monkeypatch.setattr(llm, "_request", no_further_calls)
    combined = exp.runs / "qwen_all.jsonl"
    exp._complete_qwen(root / "reviews.parquet", combined, 400)
    assert len(combined.read_text().splitlines()) == 400
    references = exp.references / "test.jsonl"
    references.write_text(references.read_text().replace('"comfort"', '"lighting"'))
    with pytest.raises(ValueError, match="reference changed"):
        exp.score()
    monkeypatch.setattr(llm, "SYSTEM", "different prompt")
    with pytest.raises(ValueError, match="Frozen"):
        exp.tag("qwen", "test")

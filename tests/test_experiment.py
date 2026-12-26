"""Tiny offline integration benchmark. None of its generated scores leave tmp_path."""

import json

import duckdb
import pytest

from gearsignal import llm, student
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
    assert "audit" not in page
    assert "hurt my hands" not in (exp.docs / "data.js").read_text()
    manual = root / "manual"
    manual.mkdir()
    first = (exp.references / "test.jsonl").read_text(encoding="utf-8").splitlines()[:3]
    (manual / "test.jsonl").write_text("\n".join(first) + "\n", encoding="utf-8")
    blind = exp.audit(manual)
    assert blind["count"] == 3
    assert set(blind["against_human"]) == {"reference", "qwen", "student"}
    assert blind["against_human"]["reference"]["micro_f1"] == 1
    assert (exp.runs / "audit_test.json").exists() and (exp.runs / "human_test.json").exists()
    def no_further_calls(*args):
        pytest.fail("Reused Qwen predictions should require no new requests")
    monkeypatch.setattr(llm, "_request", no_further_calls)
    combined = exp.runs / "qwen_all.jsonl"
    exp._complete_qwen(root / "reviews.parquet", combined, 400)
    assert len(combined.read_text().splitlines()) == 400
    monkeypatch.setattr(student, "predict", no_further_calls)
    monkeypatch.setattr(llm, "run", no_further_calls)
    files = [p for folder in (exp.runs, manual) for p in folder.rglob("*") if p.is_file()]
    before = {p: p.stat().st_mtime_ns for p in files}
    page = exp.publish(trends=True, offline=True)
    assert page["audit"]["count"] == 3
    assert page["audit"]["against_human"]["reference"]["micro_f1"] == 1
    assert {p: p.stat().st_mtime_ns for p in files} == before
    assert exp.publish()["audit"] == page["audit"]
    # Verify the cached Qwen branch separately because a tie selects the student.
    exp._check_cached_trends("qwen", combined, 400)
    rows = combined.read_text().splitlines()
    rows[0] = json.dumps({**json.loads(rows[0]), "prompt_hash": "stale"})
    combined.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="Mixed Qwen"):
        exp._check_cached_trends("qwen", combined, 400)
    combined.unlink()
    with pytest.raises(ValueError, match="completed predictions"):
        exp._check_cached_trends("qwen", combined, 400)
    saved = exp.runs / "audit_test.json"
    save(saved, {**blind, "count": 2})
    with pytest.raises(ValueError, match="Saved audit"):
        exp.publish(offline=True)
    save(saved, blind)
    (manual / "test.jsonl").unlink()
    with pytest.raises(ValueError, match="Incomplete audit"):
        exp.publish(offline=True)
    references = exp.references / "test.jsonl"
    references.write_text(references.read_text().replace('"comfort"', '"lighting"'))
    with pytest.raises(ValueError, match="reference changed"):
        exp.score()
    monkeypatch.setattr(llm, "SYSTEM", "different prompt")
    with pytest.raises(ValueError, match="Frozen"):
        exp.tag("qwen", "test")

import csv
import json
from xml.etree import ElementTree

import duckdb
import pytest

from gearsignal import ask, llm, report
from gearsignal.schema import THEMES


@pytest.fixture
def sample(tmp_path):
    reviews = tmp_path / "reviews.parquet"
    predictions = tmp_path / "predictions.jsonl"
    with duckdb.connect() as db:
        db.sql("""
            SELECT * FROM (VALUES
                ('private1', 'Corsair', 'headset', 2022),
                ('private2', 'Corsair', 'headset', 2022),
                ('private3', 'Razer', 'mouse', 2021)
            ) AS reviews(review_id, brand, product_type, year)
        """).write_parquet(str(reviews))
    rows = [
        {"review_id": "private1", "themes": ["comfort", "value"]},
        {"review_id": "private2", "themes": ["no_complaint"]},
        {"review_id": "private3", "themes": ["value"]},
    ]
    predictions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return reviews, predictions


def benchmark():
    return {"student": {
        "count": 200, "micro_f1": .5, "macro_f1": .3,
        "metrics": {"count": 200, "reviews_per_minute": 100, "debug": "private-text"},
        "per_theme": {theme: {
            "precision": .5, "recall": .5, "f1": .5, "support": 10,
            "fp": 5, "fn": 5, "examples": ["private-example"],
        } for theme in THEMES},
        "review_id": "private-id",
    }}


def test_share_uses_all_reviews_and_suppresses_small_groups(tmp_path, sample):
    docs = tmp_path / "docs"
    data = report.build(*sample, benchmark(), "student", 2, docs, {"english": 3, "debug": "private"})
    total = data["groups"][0]
    assert total["n"] == 3 and total["counts"]["value"] == 2
    assert all(row["n"] >= 2 and row["brand"] != "Razer" for row in data["groups"])
    with (docs / "trends.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    row = next(r for r in rows if r["year"] == "2022" and r["brand"] and r["product_type"])
    assert float(row["any_complaint_share"]) == .5
    assert float(row["value_share"]) == float(row["comfort_share"]) == .5
    assert float(row["no_complaint_share"]) == .5
    for name in ("data.js", "trends.csv", "scores.csv"):
        assert "private" not in (docs / name).read_text()
    assert (docs / "index.html").is_file()
    ElementTree.parse(docs / "mouse.svg")


def test_pending_report_has_no_demo_or_stale_scores(tmp_path):
    report.build(None, None, benchmark(), None, 50, tmp_path)
    data = report.build(None, None, {}, None, 50, tmp_path, {"products": 3})
    assert data["counts"] == {"products": 3}
    assert not data["groups"] and not data["results"]
    assert len((tmp_path / "scores.csv").read_text().splitlines()) == 1
    assert "student" not in (tmp_path / "data.js").read_text()
    assert len((tmp_path / "since.csv").read_text().splitlines()) == 1


def test_window_includes_suppressed_final_year(tmp_path, sample):
    reviews, predictions = sample
    with duckdb.connect() as db:
        db.execute("""COPY (SELECT * FROM (VALUES
            ('private1','Corsair','headset',2022),
            ('private2','Corsair','headset',2022),
            ('private3','Corsair','headset',2023)
        ) AS r(review_id,brand,product_type,year)) TO ? (FORMAT PARQUET)""", [str(reviews)])
    report.build(reviews, predictions, benchmark(), "student", 2, tmp_path)
    trends = tmp_path / "trends.csv"
    result = ask.answer("Top complaints for headsets since 2022", trends)
    assert result["reviews"] == 3
    assert result["themes"][0] == {"theme": "value", "count": 2, "share": 2 / 3}
    assert ask.answer("Top complaints for headsets in 2022", trends)["reviews"] == 2
    for period in ("in 2023", "since 2023"):
        with pytest.raises(ValueError, match="No published group"):
            ask.answer(f"Top complaints for headsets {period}", trends)
    assert "private" not in (tmp_path / "since.csv").read_text()


@pytest.mark.parametrize("bad", ["missing", "extra", "unknown", "duplicate", "mixed", "null"])
def test_rejects_partial_or_invalid_inputs(sample, bad):
    reviews, predictions = sample
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    if bad == "missing":
        rows.pop()
    elif bad == "extra":
        rows[0]["review_id"] = "mismatch"
    elif bad == "duplicate":
        rows[0] = rows[1]
    else:
        rows[0]["themes"] = {
            "unknown": ["bogus"], "mixed": ["comfort", "no_complaint"], "null": [None],
        }[bad]
    predictions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        report.trends(reviews, predictions, 2)


def test_no_partial_test_set_or_unbenchmarked_classifier(tmp_path, sample):
    with pytest.raises(ValueError, match="benchmarked"):
        report.build(*sample, benchmark(), "gemini", 2, tmp_path)
    results = benchmark()
    results["student"]["count"] = 199
    with pytest.raises(ValueError, match="200"):
        report.build(None, None, results, None, 2, tmp_path)


def test_publishes_metered_llm_fields_only(tmp_path):
    results = benchmark()
    for tagger, model in llm.MODELS.items():
        result = results[tagger] = benchmark()["student"]
        result["metrics"].update(
            model=model, input_tokens=1234, output_tokens=567,
            price_source=llm.PRICE_SOURCE, price_date=llm.PRICE_DATE,
            cost_per_10000_usd=1.5, prompt="private",
        )
    data = report.build(None, None, results, None, 50, tmp_path)
    gemini = data["results"]["gemini"]["metrics"]
    assert gemini["price_source"] == llm.PRICE_SOURCE
    assert gemini["cost_per_10000_usd"] == 1.5 and gemini["input_tokens"] == 1234
    assert data["results"]["qwen"]["metrics"]["cost_per_10000_usd"] is None
    assert "private" not in (tmp_path / "data.js").read_text()
    results["gemini"]["metrics"]["price_source"] = "https://example.org/private"
    with pytest.raises(ValueError, match="pricing URL"):
        report.build(None, None, results, None, 50, tmp_path)


def audited_benchmark():
    results = benchmark()
    qwen = results["qwen"] = benchmark()["student"]
    qwen["metrics"].update(model=llm.MODELS["qwen"], input_tokens=30, output_tokens=20)
    models = ("student", "qwen", "reference")
    rows = {
        k: {"count": 50, "micro_f1": .6 if k == "qwen" else .7, "macro_f1": .4,
            "exact_match": .3, "micro_f1_95ci": [.4, .9], "examples": ["private-quote"]}
        for k in models
    }
    raw = {
        "count": 50, "practice_excluded": 10, "seed": 42, "resamples": 10000,
        "against_human": {**rows, "debug": "private"},
        "against_reference": rows,
        "differences": {"qwen_minus_student": {
            "micro_f1": -.1, "micro_f1_95ci": [-.23, .04], "review_id": "private",
        }},
        "labels_per_review": {"human": 1.2, **dict.fromkeys(models, 1.4), "user": "private"},
        "sha256": "private", "theme_counts": {"private": 2},
    }
    return results, raw


def test_audit_publishes_only_numeric_fields_and_clears_when_absent(tmp_path):
    results, raw = audited_benchmark()
    public = report.build(None, None, results, None, 50, tmp_path, audit=raw)["audit"]
    assert public["count"] == 50
    assert public["practice_excluded"] == 10
    assert set(public["against_human"]) == {"qwen", "student", "reference"}
    assert set(public["against_reference"]) == {"qwen", "student"}
    assert set(public["against_reference"]["qwen"]) == {"micro_f1", "macro_f1", "exact_match"}
    assert public["differences"]["qwen_minus_student"]["micro_f1_95ci"] == [-.23, .04]
    assert "theme_counts" not in public and "sha256" not in public
    for name in ("data.js", "trends.csv", "since.csv", "scores.csv"):
        assert "private" not in (tmp_path / name).read_text(encoding="utf-8")
    report.build(None, None, results, None, 50, tmp_path)
    assert '"audit"' not in (tmp_path / "data.js").read_text(encoding="utf-8")


@pytest.mark.parametrize("path,value", [
    ("count", True),
    ("practice_excluded", 151),
    ("labels_per_review.human", "private"),
    ("against_human.reference.micro_f1", float("nan")),
    ("against_human.qwen.micro_f1_95ci", [0, 1, "private"]),
    ("against_reference.student.count", 49),
    ("differences.qwen_minus_student.micro_f1", .5),
    ("differences.qwen_minus_student.micro_f1_95ci", [.4, .2]),
])
def test_bad_audit_rejected_before_any_export(tmp_path, path, value):
    results, raw = audited_benchmark()
    *parts, field = path.split(".")
    target = raw
    for part in parts:
        target = target[part]
    target[field] = value
    with pytest.raises(ValueError):
        report.build(None, None, results, None, 50, tmp_path, audit=raw)
    assert not (tmp_path / "data.js").exists()

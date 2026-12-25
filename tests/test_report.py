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

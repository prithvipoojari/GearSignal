"""Cross-check the published report using only the public downloads."""

import csv
import json
from pathlib import Path

import pytest

from gearsignal.schema import THEMES

DOCS = Path(__file__).resolve().parents[1] / "docs"


def page():
    script = (DOCS / "data.js").read_text(encoding="utf-8").strip()
    return json.loads(script.removeprefix("window.GearSignal = ").removesuffix(";"))


def rows(name):
    with (DOCS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_public_counts_reproduce_benchmark_f1():
    scores = rows("scores.csv")
    results = page()["results"]
    assert {row["tagger"] for row in scores} == set(results)
    for model, result in results.items():
        data = [row for row in scores if row["tagger"] == model]
        assert [row["theme"] for row in data] == list(THEMES)
        numerator = denominator = macro = 0
        for row in data:
            missed, extra = int(row["fn"]), int(row["fp"])
            hits = int(row["support"]) - missed
            assert min(missed, extra, hits) >= 0
            total = 2 * hits + missed + extra
            f1 = 2 * hits / total if total else 0
            assert f1 == pytest.approx(float(row["f1"]))
            assert f1 == pytest.approx(result["per_theme"][row["theme"]]["f1"])
            numerator += 2 * hits
            denominator += total
            macro += f1
        assert result["micro_f1"] == pytest.approx(numerator / denominator)
        assert result["macro_f1"] == pytest.approx(macro / len(THEMES))


def test_public_trends_match_charts_and_suppress_small_groups():
    data = page()
    trends = rows("trends.csv")
    for row, group in zip(trends, data["groups"], strict=True):
        assert int(row["reviews"]) == group["n"]
        assert {t: int(row[t + "_count"]) for t in THEMES} == group["counts"]
    for row in trends + rows("since.csv"):
        n = int(row["reviews"])
        assert n >= data["minimum"] >= 50
        assert int(row["any_complaint_count"]) + int(row["no_complaint_count"]) == n
        for key in ("any_complaint", *THEMES):
            count = int(row[key + "_count"])
            assert 0 <= count <= n
            assert float(row[key + "_share"]) == round(count / n, 8)

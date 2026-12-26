"""Publish a strict subset of measured results and full-corpus aggregates."""

import csv
import json
import math
import shutil
from datetime import date
from pathlib import Path

import duckdb

from .llm import MODELS, PRICE_SOURCE
from .schema import BRANDS, THEMES, TYPES

TAGGERS = ("qwen", "gemini", "student")
STAGES = (
    "metadata_rows", "products", "review_rows", "joined", "valid", "long_enough",
    "unique_text", "english",
)
ASSETS = Path(__file__).resolve().parents[2] / "docs"


def _tables(reviews: Path, predictions: Path, minimum: int) -> tuple[list[dict], list[dict]]:
    """Compute annual groups and complete multi-year windows before suppression."""
    if minimum < 1:
        raise ValueError("minimum must be positive")
    with duckdb.connect() as db:
        db.execute("SET memory_limit = '2GB'")
        db.execute("SET threads = 4")
        db.execute(
            "CREATE TEMP TABLE r AS SELECT review_id, brand, product_type, year FROM read_parquet(?)",
            [str(reviews)],
        )
        db.execute(
            """CREATE TEMP TABLE p AS
               SELECT review_id, themes FROM read_json(?, format='newline_delimited',
                   columns={review_id:'VARCHAR', themes:'VARCHAR[]'})""",
            [str(predictions)],
        )
        # Reject ambiguous joins, unrecognized dimensions and invalid theme combinations.
        review_count, distinct_ids, valid = db.execute(
            """SELECT count(*), count(DISTINCT review_id),
                      count(*) FILTER (WHERE list_contains(?, brand)
                        AND list_contains(?, product_type) AND year BETWEEN 1970 AND 2023)
               FROM r""",
            [list(BRANDS), list(TYPES)],
        ).fetchone()
        if not review_count or review_count != distinct_ids or valid != review_count:
            raise ValueError("Empty corpus, invalid review dimensions or duplicate review IDs")
        pred_count, distinct_ids, valid = db.execute(
            """SELECT count(*), count(DISTINCT review_id),
                      count(*) FILTER (WHERE len(themes) > 0
                        AND len(list_distinct(themes)) = len(themes)
                        AND list_has_all(?, themes)
                        AND (len(themes) = 1 OR NOT list_contains(themes, 'no_complaint')))
               FROM p""",
            [list(THEMES)],
        ).fetchone()
        if valid != pred_count:
            raise ValueError("Predictions contain invalid themes")
        matched = db.execute("SELECT count(*) FROM r JOIN p USING (review_id)").fetchone()[0]
        if not (matched == review_count == pred_count == distinct_ids):
            raise ValueError("Trends require exactly one prediction for every review")
        # Column names come from the fixed schema, never from model output.
        measures = ", ".join(
            f"count(*) FILTER (WHERE list_contains(themes, '{theme}'))" for theme in THEMES
        )
        rows = db.execute(
            f"""SELECT brand, product_type, year, count(*), {measures}
                FROM r JOIN p USING (review_id)
                GROUP BY CUBE(brand, product_type, year)
                ORDER BY brand NULLS FIRST, product_type NULLS FIRST, year NULLS FIRST"""
        ).fetchall()
    def group(b, p, y, n, hits):
        return dict(brand=b, product_type=p, year=y, n=n, counts=dict(zip(THEMES, hits, strict=True)))

    groups = [group(b, p, y, n, hits) for b, p, y, n, *hits in rows if n >= minimum]
    if not groups:
        raise ValueError("Corpus is below the minimum reporting threshold")
    # Include even low-volume years in a window's denominator. Only export a
    # window if the combined sample meets the same minimum as annual groups.
    annual = {(b, p, y): (n, hits) for b, p, y, n, *hits in rows if y is not None}
    years = [y for _, _, y in annual]
    windows = []
    for row in groups:
        if row["year"] is not None:
            continue
        b, p = row["brand"], row["product_type"]
        total, sums = 0, [0] * len(THEMES)
        for year in range(max(years), min(years) - 1, -1):
            if (b, p, year) in annual:
                n, hits = annual[b, p, year]
                total += n
                sums = [x + y for x, y in zip(sums, hits, strict=True)]
            if total >= minimum:
                windows.append(group(b, p, year, total, sums))
    return groups, windows


def trends(reviews: Path, predictions: Path, minimum: int) -> list[dict]:
    return _tables(reviews, predictions, minimum)[0]


def _count(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer count")
    return value


def _number(value: float, maximum: float = math.inf, *, minimum: float = 0) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError("Invalid metric")
    return value


def _public_results(results: dict) -> dict:
    """Never serialize arbitrary evaluator diagnostics, review IDs, prompts or text."""
    if not results:
        return {}
    if set(results) - set(TAGGERS):
        raise ValueError("Unexpected tagger")
    public = {}
    for tagger in TAGGERS:
        if tagger not in results:
            continue
        result = results[tagger]
        if result["count"] != 200:
            raise ValueError("Expected 200 held-out scores per tagger")
        scores = {}
        for theme in THEMES:
            row = result["per_theme"][theme]
            scores[theme] = {k: _number(row[k], 1) for k in ("precision", "recall", "f1")}
            scores[theme]["support"] = _count(row["support"])
            scores[theme].update({k: _count(row[k]) for k in ("fp", "fn") if k in row})
        raw = result["metrics"]
        metrics = {
            "count": _count(raw["count"]),
            "reviews_per_minute": _number(raw["reviews_per_minute"]),
            "cost_per_10000_usd": None,
        }
        if tagger in ("qwen", "gemini"):
            if raw["model"] != MODELS[tagger]:
                raise ValueError("Unexpected model name")
            metrics["model"] = raw["model"]
            for key in ("input_tokens", "output_tokens"):
                metrics[key] = _count(raw[key])
        if tagger == "gemini":
            metrics["cost_per_10000_usd"] = _number(raw["cost_per_10000_usd"])
            metrics["price_date"] = date.fromisoformat(raw["price_date"]).isoformat()
            if raw["price_source"] != PRICE_SOURCE:
                raise ValueError("Expected a Google Gemini pricing URL")
            metrics["price_source"] = raw["price_source"]
        public[tagger] = {
            "count": 200,
            "micro_f1": _number(result["micro_f1"], 1),
            "macro_f1": _number(result["macro_f1"], 1),
            "per_theme": scores,
            "metrics": metrics,
        }
    return public


def _interval(values: list, *, minimum: float = 0) -> list[float]:
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError("Expected two numeric confidence limits")
    low, high = (_number(value, 1, minimum=minimum) for value in values)
    if low > high:
        raise ValueError("Invalid confidence limits")
    return [low, high]


def _public_audit(raw: dict) -> dict:
    """Build a numeric allowlist. Private diagnostics, IDs and locks stay local."""
    count = _count(raw["count"])
    excluded = _count(raw["practice_excluded"])
    resamples = _count(raw["resamples"])
    if not count or count + excluded > 200 or not resamples:
        raise ValueError("Invalid audit size")

    def metrics(row, *, interval=False):
        if _count(row["count"]) != count:
            raise ValueError("Audit comparisons must cover the same blind subset")
        result = {k: _number(row[k], 1) for k in ("micro_f1", "macro_f1", "exact_match")}
        if interval:
            result["micro_f1_95ci"] = _interval(row["micro_f1_95ci"])
        return result

    models = ("qwen", "student")
    human = {k: metrics(raw["against_human"][k], interval=True) for k in (*models, "reference")}
    gap = raw["differences"]["qwen_minus_student"]
    delta = _number(gap["micro_f1"], 1, minimum=-1)
    expected = human["qwen"]["micro_f1"] - human["student"]["micro_f1"]
    if not math.isclose(delta, expected, abs_tol=1e-12):
        raise ValueError("Audit difference does not match the paired scores")
    return {
        "count": count,
        "practice_excluded": excluded,
        "resamples": resamples,
        "seed": _count(raw["seed"]),
        "against_human": human,
        "against_reference": {k: metrics(raw["against_reference"][k]) for k in models},
        "differences": {"qwen_minus_student": {
            "micro_f1": delta, "micro_f1_95ci": _interval(gap["micro_f1_95ci"], minimum=-1),
        }},
        "labels_per_review": {
            k: _number(raw["labels_per_review"][k], len(THEMES) - 1, minimum=1)
            for k in ("human", *models, "reference")
        },
    }


def _write_groups(path: Path, groups: list[dict], year_column: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        columns = ("any_complaint", *THEMES)
        writer.writerow(["brand", "product_type", year_column, "reviews", *[
            f"{theme}_{suffix}" for theme in columns for suffix in ("count", "share")
        ]])
        for row in groups:
            n, counts = row["n"], row["counts"]
            hits = [n - counts["no_complaint"], *(counts[t] for t in THEMES)]
            writer.writerow([row["brand"], row["product_type"], row["year"], n, *[
                value for count in hits for value in (count, round(count / n, 8))
            ]])


def _export_csv(docs: Path, groups: list[dict], results: dict) -> None:
    _write_groups(docs / "trends.csv", groups, "year")
    with (docs / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["precision", "recall", "f1", "support", "fp", "fn"]
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["tagger", "theme", *fields])
        for tagger, result in results.items():
            for theme, scores in result["per_theme"].items():
                writer.writerow([tagger, theme, *(scores.get(key) for key in fields)])


def build(
    reviews: Path | None,
    predictions: Path | None,
    results: dict,
    tagger: str | None,
    minimum: int,
    docs: Path,
    counts: dict | None = None,
    *,
    audit: dict | None = None,
) -> dict:
    """Regenerate a portable Pages directory. Leave unavailable sections explicitly pending."""
    if _count(minimum) == 0:
        raise ValueError("minimum must be positive")
    scores = _public_results(results)
    funnel = {k: _count(counts[k]) for k in STAGES if counts and k in counts}
    groups, windows = [], []
    if reviews is not None or predictions is not None:
        if reviews is None or predictions is None or tagger not in scores:
            raise ValueError("Trends need reviews, predictions and a benchmarked tagger")
        groups, windows = _tables(reviews, predictions, minimum)
        if "english" in funnel and funnel["english"] != groups[0]["n"]:
            raise ValueError("Filtered review count does not match the trend corpus")
    data = {
        "minimum": minimum, "counts": funnel, "results": scores,
        "tagger": tagger if groups else None, "groups": groups,
    }
    if audit is not None:
        if not {"qwen", "student"} <= scores.keys():
            raise ValueError("Audit requires both local benchmark results")
        try:
            data["audit"] = _public_audit(audit)
        except (TypeError, KeyError):
            raise ValueError("Incomplete audit metrics") from None
    docs.mkdir(parents=True, exist_ok=True)
    if docs.resolve() != ASSETS.resolve():
        for asset in ("index.html", "styles.css", "report.js", "mouse.svg"):
            shutil.copyfile(ASSETS / asset, docs / asset)
    _export_csv(docs, groups, scores)
    _write_groups(docs / "since.csv", windows, "start_year")
    (docs / "data.js").write_text(
        "window.GearSignal = " + json.dumps(data, ensure_ascii=True, allow_nan=False) + ";\n",
        encoding="utf-8", newline="\n",
    )
    return data

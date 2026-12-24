"""Distill Qwen labels into a CPU classifier. Load only local, trusted joblib files."""

import json
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from time import perf_counter

import duckdb
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .evaluation import read_labels
from .schema import THEMES

MODEL_NAME = "tfidf-logistic"
COMPLAINTS = tuple(theme for theme in THEMES if theme != "no_complaint")
BATCH_SIZE = 1024


def _rows(source: Path) -> Iterator[tuple[str, str, str]]:
    if source.suffix == ".parquet":
        with duckdb.connect() as db:
            query = "SELECT review_id, title, text FROM read_parquet(?)"
            result = db.execute(query, [str(source)])
            while batch := result.fetchmany(BATCH_SIZE):
                yield from batch
    elif source.suffix == ".jsonl":
        with source.open(encoding="utf-8-sig") as rows:
            for line_number, line in enumerate(rows, 1):
                try:
                    row = json.loads(line)
                    yield row["review_id"], row["title"], row["text"]
                except (KeyError, TypeError, ValueError):
                    raise ValueError(f"Invalid review in {source.name} line {line_number}") from None
    else:
        raise ValueError("Review input must be a .jsonl or .parquet file")


def _reviews(source: Path) -> Iterator[tuple[str, str]]:
    for index, (review_id, title, text) in enumerate(_rows(source), 1):
        if (
            not isinstance(review_id, str) or not review_id.strip()
            or not isinstance(title, str) or not isinstance(text, str) or not text.strip()
        ):
            raise ValueError(f"Invalid review ID, title or text in {source.name} row {index}")
        yield review_id, f"{title} {text}"


def _save_metrics(artifact: Path, summary: dict) -> dict:
    artifact.with_suffix(".metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def train(source: Path, pseudo: Path, model_path: Path, excluded_ids: set[str]) -> dict:
    """Fit only on the designated review sample and its complete Qwen predictions."""
    if model_path.resolve() in {source.resolve(), pseudo.resolve()}:
        raise ValueError("Model must be separate from training inputs")
    start = perf_counter()
    labels = read_labels(pseudo, max_records=20_000)
    if labels.keys() & excluded_ids:
        raise ValueError("Training predictions overlap the protected dev or test split")

    documents, targets = [], []
    for review_id, document in _reviews(source):
        if review_id not in labels:
            raise ValueError("Missing Qwen prediction or duplicate training review")
        documents.append(document)
        targets.append(labels.pop(review_id))
    if labels:
        raise ValueError("Extra Qwen predictions outside the training sample")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=75_000, sublinear_tf=True
    )
    features = vectorizer.fit_transform(documents)
    models = {}
    counts = {}
    for theme in COMPLAINTS:
        y = [int(theme in row) for row in targets]
        counts[theme] = sum(y)
        # A small pilot can have zero positives or zero negatives for a theme.
        if counts[theme] in (0, len(y)):
            models[theme] = y[0]
        else:
            models[theme] = LogisticRegression(
                solver="lbfgs", class_weight="balanced", max_iter=500
            ).fit(features, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((vectorizer, models), model_path)
    return _save_metrics(model_path, {
        "model": MODEL_NAME,
        "count": len(targets),
        "features": features.shape[1],
        "positive_counts": counts,
        "constant_themes": [theme for theme, model in models.items() if isinstance(model, int)],
        "elapsed_seconds": perf_counter() - start,
    })


def predict(source: Path, model_path: Path, output: Path) -> dict:
    """Stream predictions in bounded batches. Include model loading and I/O in timing."""
    if output.resolve() in {source.resolve(), model_path.resolve()}:
        raise ValueError("Predictions must be separate from model and reviews")
    start = perf_counter()
    vectorizer, models = joblib.load(model_path)
    if tuple(models) != COMPLAINTS:
        raise ValueError("Model themes differ from current schema. Retrain the student.")

    reviews = _reviews(source)
    count = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(output.suffix + ".tmp")
    with pending.open("w", encoding="utf-8") as sink:
        while batch := list(islice(reviews, BATCH_SIZE)):
            ids, documents = zip(*batch)
            features = vectorizer.transform(documents)
            predictions = [[] for _ in ids]
            for theme, model in models.items():
                # Binary logistic predict uses a strict probability > 0.5.
                # Derive no_complaint only if every complaint classifier abstains.
                flags = [model] * len(batch) if isinstance(model, int) else model.predict(features)
                for row, flag in zip(predictions, flags, strict=True):
                    if flag:
                        row.append(theme)
            for review_id, themes in zip(ids, predictions, strict=True):
                row = {"review_id": review_id, "themes": themes or ["no_complaint"]}
                sink.write(json.dumps(row) + "\n")
            count += len(batch)
    if count == 0:
        raise ValueError("No reviews to predict")
    pending.replace(output)
    elapsed = perf_counter() - start
    return _save_metrics(output, {
        "model": MODEL_NAME,
        "count": count,
        "elapsed_seconds": elapsed,
        "reviews_per_minute": count * 60 / elapsed,
        "cost_per_10000_usd": None,
    })

"""Paired, multi-label evaluation. Only aggregate scores belong in public reports."""

import json
from collections import Counter
from pathlib import Path

from .schema import THEMES, Labels


def read_labels(
    path: Path, *, max_records: int = 20_000, labels_only: bool = False
) -> dict[str, frozenset[str]]:
    """Read reference labels or predictions, discarding optional run diagnostics."""
    labels = {}
    with path.open(encoding="utf-8-sig") as rows:
        for line_number, line in enumerate(rows, 1):
            location = f"{path.name} line {line_number}"
            if line_number > max_records:
                raise ValueError(f"{path.name} exceeds the limit of {max_records} records")
            try:
                row = json.loads(line)
                if labels_only and set(row) != {"review_id", "themes"}:
                    raise ValueError
                review_id = row["review_id"]
                themes = Labels(themes=row["themes"]).themes
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"{location} has invalid JSON, review_id or themes") from None
            if not isinstance(review_id, str) or not review_id or review_id != review_id.strip():
                raise ValueError(f"{location} has an invalid review_id")
            if review_id in labels:
                raise ValueError(f"{location} has a duplicate review_id")
            labels[review_id] = frozenset(themes)
    if not labels:
        raise ValueError(f"{path.name} contains no labels")
    return labels


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _scores(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def compare(
    truth: dict[str, frozenset[str]], guesses: dict[str, frozenset[str]]
) -> tuple[dict, list[dict]]:
    """Score labels for the same reviews. Macro averages all themes including
    no_complaint. Undefined scores are zero. Returns scores and private mistakes.
    """
    if truth.keys() != guesses.keys():
        missing = len(truth.keys() - guesses.keys())
        extra = len(guesses.keys() - truth.keys())
        raise ValueError(f"Prediction IDs differ from references ({missing} missing, {extra} extra)")

    tp, fp, fn = Counter(), Counter(), Counter()
    mistakes = []
    for review_id, actual in truth.items():
        predicted = guesses[review_id]
        tp.update(actual & predicted)
        fp.update(predicted - actual)
        fn.update(actual - predicted)
        if actual != predicted:
            mistakes.append({
                "review_id": review_id,
                "gold": sorted(actual),
                "predicted": sorted(predicted),
                "missed": sorted(actual - predicted),
                "extra": sorted(predicted - actual),
            })

    per_theme = {theme: _scores(tp[theme], fp[theme], fn[theme]) for theme in THEMES}
    micro = _scores(tp.total(), fp.total(), fn.total())
    return {
        "count": len(truth),
        "micro_f1": micro["f1"],
        "macro_f1": sum(metrics["f1"] for metrics in per_theme.values()) / len(THEMES),
        "exact_match": (len(truth) - len(mistakes)) / len(truth),
        "error_count": len(mistakes),
        "per_theme": per_theme,
    }, mistakes


def evaluate(
    gold: Path,
    predictions: Path,
    *,
    expected_count: int = 200,
    errors: Path | None = None,
) -> dict:
    """Require a complete paired split. Optional error rows are private."""
    truth = read_labels(gold, max_records=expected_count)
    if len(truth) != expected_count:
        raise ValueError(f"Expected {expected_count} reference rows, got {len(truth)}")
    guesses = read_labels(predictions, max_records=expected_count)
    scores, mistakes = compare(truth, guesses)
    if errors is not None:
        if errors.resolve() in {gold.resolve(), predictions.resolve()}:
            raise ValueError("Error output must be separate from scoring inputs")
        errors.parent.mkdir(parents=True, exist_ok=True)
        errors.write_text("".join(json.dumps(row) + "\n" for row in mistakes), encoding="utf-8")
    return scores

"""Score the frozen test outputs against the author's own blind labels.

This is a fixed-order subset of the stratified test split. Its mix of products
and ratings can differ from both the test split and the full review population.
Practice reviews that received feedback are excluded. The first scoring freezes
the blind labels. Later runs may add reviews but never change scored ones, so
corrections belong in a separate file. Only aggregates leave this module.
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .evaluation import compare, read_labels
from .schema import THEMES


def score(
    human: Path,
    practice: Path,
    split: Path,
    reference: Path,
    predictions: dict[str, Path],
    lock: Path,
    *,
    resamples: int = 10_000,
    seed: int = 42,
    verify_only: bool = False,
) -> dict:
    if type(resamples) is not int or resamples < 1:
        raise ValueError("Expected a positive bootstrap resample count")
    with split.open(encoding="utf-8") as rows:
        order = [json.loads(line)["review_id"] for line in rows]
    if len(set(order)) != len(order):
        raise ValueError("Duplicate test review")
    if human.resolve() in {p.resolve() for p in [reference, *predictions.values()]}:
        raise ValueError("Blind labels must be separate from the reference and predictions")
    labeled = read_labels(human, max_records=len(order), labels_only=True)
    if list(labeled) != order[:len(labeled)]:
        raise ValueError("Hand labels must follow the test split order from its first review")
    skipped = set()
    if practice.exists():
        calibration = json.loads(practice.read_text(encoding="utf-8"))
        ids = calibration.get("review_ids") if isinstance(calibration, dict) else None
        if (not isinstance(ids, list) or any(not isinstance(i, str) or i not in labeled for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Practice IDs must be distinct reviews from the hand-labeled subset")
        skipped = set(ids)
    truth = {review_id: themes for review_id, themes in labeled.items() if review_id not in skipped}
    if not truth:
        raise ValueError("No blind labels to score")

    outputs = {}
    for name, path in {"reference": reference, **predictions}.items():
        labels = read_labels(path, max_records=len(order))
        if labels.keys() != set(order):
            raise ValueError(f"{path.name} does not cover the test split")
        outputs[name] = {review_id: labels[review_id] for review_id in truth}
    _freeze(truth, skipped, lock, verify_only)

    against_human = {name: compare(truth, labels)[0] for name, labels in outputs.items()}
    against_reference = {
        name: compare(outputs["reference"], outputs[name])[0] for name in predictions
    }

    # Paired bootstrap: every resample scores all outputs on the same reviews.
    ids = list(truth)
    counts = {
        name: [_counts(truth[review_id], labels[review_id]) for review_id in ids]
        for name, labels in outputs.items()
    }
    rng = random.Random(seed)
    samples = {name: [] for name in outputs}
    for _ in range(resamples):
        draw = rng.choices(range(len(ids)), k=len(ids))
        for name, rows in counts.items():
            samples[name].append(_micro_f1([rows[i] for i in draw]))
    for name, values in samples.items():
        against_human[name]["micro_f1_95ci"] = _interval(values)

    names = list(outputs)
    differences = {}
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            gaps = [a - b for a, b in zip(samples[first], samples[second], strict=True)]
            differences[f"{first}_minus_{second}"] = {
                "micro_f1": against_human[first]["micro_f1"] - against_human[second]["micro_f1"],
                "micro_f1_95ci": _interval(gaps),
                "share_at_or_below_zero": sum(gap <= 0 for gap in gaps) / resamples,
            }

    everyone = {"human": truth, **outputs}
    return {
        "count": len(truth),
        "practice_excluded": len(labeled) - len(truth),
        "resamples": resamples,
        "seed": seed,
        "against_human": against_human,
        "against_reference": against_reference,
        "differences": differences,
        "labels_per_review": {
            name: sum(map(len, labels.values())) / len(truth) for name, labels in everyone.items()
        },
        "theme_counts": {name: _tally(labels) for name, labels in everyone.items()},
    }


def _counts(actual, predicted):
    return len(actual & predicted), len(predicted - actual), len(actual - predicted)


def _micro_f1(rows):
    tp, fp, fn = (sum(column) for column in zip(*rows, strict=True))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def _interval(values):
    ordered = sorted(values)
    return [ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered)) - 1]]


def _tally(labels):
    counts = Counter(theme for themes in labels.values() for theme in themes)
    return {theme: counts[theme] for theme in THEMES}


def _fingerprint(truth):
    canonical = json.dumps([[review_id, sorted(themes)] for review_id, themes in truth.items()])
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _freeze(truth, skipped, lock, verify_only):
    """Allow reviews added after scoring, never edits to reviews already scored."""
    practice_hash = hashlib.sha256(json.dumps(sorted(skipped)).encode()).hexdigest()
    if lock.exists():
        frozen = json.loads(lock.read_text(encoding="utf-8"))
        count = frozen.get("count") if isinstance(frozen, dict) else None
        if type(count) is not int or count < 1:
            raise ValueError("Invalid blind label lock")
        scored = dict(list(truth.items())[:count])
        # Early locks included only the fingerprint of the non-practice rows.
        if (len(truth) < count or _fingerprint(scored) != frozen.get("sha256")
                or frozen.get("practice_sha256", practice_hash) != practice_hash):
            raise ValueError(
                "Blind labels changed after scoring. Keep them and record corrections separately."
            )
        if verify_only:
            if count != len(truth):
                raise ValueError("Unscored blind labels found. Run audit before reporting.")
            return
    elif verify_only:
        raise ValueError("Missing blind label lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    record = {"count": len(truth), "sha256": _fingerprint(truth), "practice_sha256": practice_hash}
    lock.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

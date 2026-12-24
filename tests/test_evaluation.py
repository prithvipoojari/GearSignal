import json

import pytest
from sklearn.metrics import f1_score, precision_recall_fscore_support

from gearsignal.evaluation import evaluate, read_labels
from gearsignal.schema import THEMES


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for identifier, themes in rows:
            out.write(json.dumps({"review_id": identifier, "themes": themes, "text": "private"}) + "\n")
    return path


def test_paired_counts_and_private_failures(tmp_path):
    gold = write_rows(tmp_path / "ref.jsonl", [
        ("a-private", ["software", "durability"]),
        ("b", ["software"]),
        ("c", ["no_complaint"]),
        ("d", ["value"]),
    ])
    # Predictions arrive in a different order.
    pred = write_rows(tmp_path / "pred.jsonl", [
        ("d", ["value"]),
        ("b", ["no_complaint"]),
        ("a-private", ["software", "value"]),
        ("c", ["no_complaint"]),
    ])
    errors = tmp_path / "local" / "errors.jsonl"
    scores = evaluate(gold, pred, expected_count=4, errors=errors)
    assert scores["count"] == 4
    assert scores["error_count"] == 2
    assert scores["exact_match"] == 0.5
    assert scores["micro_f1"] == 0.6
    # Three themes have F1 = 2/3. All other themes have F1 = 0.
    assert scores["macro_f1"] == pytest.approx(2 / len(THEMES))
    assert scores["per_theme"]["software"] == {
        "tp": 1, "fp": 0, "fn": 1, "precision": 1, "recall": 0.5, "f1": 2 / 3, "support": 2
    }
    assert scores["per_theme"]["value"]["precision"] == 0.5
    assert scores["per_theme"]["support"]["precision"] == 0
    assert scores["per_theme"]["durability"]["recall"] == 0
    assert "private" not in json.dumps(scores)
    mistakes = [json.loads(line) for line in errors.read_text(encoding="utf-8").splitlines()]
    assert len(mistakes) == 2
    assert mistakes[0] == {
        "review_id": "a-private", "gold": ["durability", "software"],
        "predicted": ["software", "value"], "missed": ["durability"], "extra": ["value"],
    }


def test_held_out_metrics_match_sklearn(tmp_path):
    # Synthetic rows exercise every class and combinations of complaints.
    classes = [[t] for t in THEMES] + [["software", "lighting"], ["switches", "comfort"]]
    actual = [classes[i % len(classes)] for i in range(200)]
    predicted = [labels if i % 3 else ["comfort"] for i, labels in enumerate(actual)]
    ref = write_rows(tmp_path / "ref.jsonl", [(str(i), t) for i, t in enumerate(actual)])
    pred = write_rows(tmp_path / "pred.jsonl", [(str(i), t) for i, t in enumerate(predicted)])
    scores = evaluate(ref, pred)
    y = [[int(t in row) for t in THEMES] for row in actual]
    y_hat = [[int(t in row) for t in THEMES] for row in predicted]
    for average in ("micro", "macro"):
        assert scores[f"{average}_f1"] == pytest.approx(f1_score(y, y_hat, average=average))
    prfs = precision_recall_fscore_support(y, y_hat, average=None, zero_division=0)
    for i, theme in enumerate(THEMES):
        row = scores["per_theme"][theme]
        for key, array in zip(("precision", "recall", "f1", "support"), prfs, strict=True):
            assert row[key] == pytest.approx(array[i])


@pytest.mark.parametrize("rows", [
    [], [("a", [])], [("a", ["unknown"])], [("a", "software")],
    [("a", ["software", "software"])], [("a", ["software", "no_complaint"])],
    [(None, ["value"])], [("  ", ["value"])], [("a", ["value"]), ("a", ["value"])],
])
def test_invalid_labels_are_never_scored(tmp_path, rows):
    with pytest.raises(ValueError):
        read_labels(write_rows(tmp_path / "labels.jsonl", rows))


def test_partial_scores_or_wrong_split_rejected(tmp_path):
    ref = write_rows(tmp_path / "ref.jsonl", [("a", ["support"]), ("b", ["value"])])
    partial = write_rows(tmp_path / "partial.jsonl", [("a", ["value"])])
    other = write_rows(tmp_path / "other.jsonl", [("a", ["support"]), ("c", ["value"])])
    with pytest.raises(ValueError, match="200"):
        evaluate(ref, ref)
    with pytest.raises(ValueError, match="1 missing, 0 extra"):
        evaluate(ref, partial, expected_count=2)
    with pytest.raises(ValueError, match="1 missing, 1 extra"):
        evaluate(ref, other, expected_count=2)
    with pytest.raises(ValueError, match="limit"):
        evaluate(partial, ref, expected_count=1)


def test_perfect_alignment_clears_old_errors(tmp_path):
    path = write_rows(tmp_path / "reference.jsonl", [(t, [t]) for t in THEMES])
    errors = tmp_path / "errors.jsonl"
    errors.write_text("previous mistakes", encoding="utf-8")
    scores = evaluate(path, path, expected_count=len(THEMES), errors=errors)
    assert scores["macro_f1"] == scores["micro_f1"] == scores["exact_match"] == 1
    assert errors.read_text(encoding="utf-8") == ""

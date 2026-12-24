import json

import duckdb
import pytest

from gearsignal import student
from gearsignal.evaluation import read_labels


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def review(identifier, negative):
    return {
        "review_id": identifier, "product_type": "mouse", "title": "Mouse",
        "text": "The app crashes and the price is absurd." if negative else "Great fit and feel.",
    }


@pytest.fixture
def examples(tmp_path):
    # Shuffled teacher labels. Two varying themes and several absent themes.
    reviews = [review(str(i), i % 2) for i in range(12)]
    pseudo = [
        {"review_id": str(i), "themes": ["software", "value"] if i % 2 else ["no_complaint"]}
        for i in reversed(range(12))
    ]
    source = write_jsonl(tmp_path / "training.jsonl", reviews)
    teacher = write_jsonl(tmp_path / "pseudo.jsonl", pseudo)
    return source, teacher, tmp_path / "models" / "student.joblib"


@pytest.mark.parametrize("parquet", [True, False])
def test_train_and_stream_predictions(tmp_path, examples, monkeypatch, parquet):
    source, teacher, model = examples
    trained = student.train(source, teacher, model, {"a", "b", "c"})
    assert trained["count"] == 12
    assert trained["positive_counts"]["value"] == 6
    assert "sound_mic" in trained["constant_themes"]
    assert "software" not in trained["constant_themes"]
    monkeypatch.setattr(student, "BATCH_SIZE", 2)
    test_file = write_jsonl(tmp_path / "test.jsonl", [
        review("a", True), review("b", False), review("c", True)
    ])
    if parquet:
        with duckdb.connect() as db:
            db.read_json(str(test_file)).to_parquet(str(tmp_path / "reviews.parquet"))
        test_file = tmp_path / "reviews.parquet"

    out = tmp_path / "predictions" / "test.jsonl"
    measured = student.predict(test_file, model, out)
    assert read_labels(out) == {
        "a": {"software", "value"}, "b": {"no_complaint"}, "c": {"software", "value"}
    }
    assert measured["reviews_per_minute"] > 0
    assert measured["count"] == 3
    assert measured["cost_per_10000_usd"] is None
    assert measured == json.loads(out.with_suffix(".metrics.json").read_text(encoding="utf-8"))


def test_no_holdout_overlap(examples):
    source, teacher, model = examples
    with pytest.raises(ValueError, match="overlap"):
        student.train(source, teacher, model, {"10"})
    assert not model.exists()


def test_probability_ties_do_not_trigger_a_complaint(tmp_path, examples):
    source, teacher, model = examples
    # Identical features with balanced positive/negative targets give probability 0.5.
    write_jsonl(source, [review(str(i), False) for i in range(12)])
    student.train(source, teacher, model, set())
    out = tmp_path / "pred.jsonl"
    student.predict(source, model, out)
    assert all(themes == {"no_complaint"} for themes in read_labels(out).values())


@pytest.mark.parametrize("replace", ["duplicate", "extra", "missing"])
def test_partial_or_misaligned_training_data_rejected(examples, replace):
    source, teacher, model = examples
    rows = [json.loads(row) for row in source.read_text(encoding="utf-8").splitlines()]
    if replace == "duplicate":
        rows[-1] = rows[0]
    elif replace == "missing":
        rows.pop()
    else:
        rows.append(review("another", False))
    write_jsonl(source, rows)
    with pytest.raises(ValueError, match="Qwen"):
        student.train(source, teacher, model, set())
    assert not model.exists()


def test_all_positive_constant_and_no_partial_output(tmp_path, examples):
    source, teacher, model = examples
    write_jsonl(teacher, [{"review_id": str(i), "themes": ["lighting"]} for i in range(12)])
    student.train(source, teacher, model, set())
    out = tmp_path / "pred.jsonl"
    student.predict(source, model, out)
    assert all(themes == {"lighting"} for themes in read_labels(out).values())
    original = out.read_bytes()
    write_jsonl(source, [review("a", True), {"review_id": "b"}])
    with pytest.raises(ValueError, match="Invalid review"):
        student.predict(source, model, out)
    assert out.read_bytes() == original

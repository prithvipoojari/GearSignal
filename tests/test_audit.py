"""Blind-label audit of a fixed-order subset with practice exclusion and paired margins."""

import json

import pytest

from gearsignal.audit import score
from gearsignal.evaluation import compare

IDS = [f"private-{i}" for i in range(8)]
HUMAN = [
    (IDS[0], ["value"]),  # practice round, excluded
    (IDS[1], ["durability"]),
    (IDS[2], ["durability", "comfort"]),
    (IDS[3], ["no_complaint"]),
    (IDS[4], ["software"]),
]
LATER = (IDS[5], ["lighting"])


def write(path, rows):
    path.write_text("".join(json.dumps({"review_id": r, "themes": t}) + "\n" for r, t in rows),
                    encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path):
    split = tmp_path / "split.jsonl"
    split.write_text("".join(json.dumps({"review_id": r, "text": "private"}) + "\n" for r in IDS),
                     encoding="utf-8")
    practice = tmp_path / "calibration.json"
    practice.write_text(json.dumps({"review_ids": [IDS[0]]}), encoding="utf-8")
    human = dict(HUMAN)
    return {
        "human": write(tmp_path / "human.jsonl", HUMAN),
        "practice": practice,
        "split": split,
        "reference": write(tmp_path / "reference.jsonl", [(r, ["durability"]) for r in IDS]),
        "predictions": {
            "qwen": write(tmp_path / "qwen.jsonl", [(r, human.get(r, ["other"])) for r in IDS]),
            "student": write(tmp_path / "student.jsonl", [(r, ["comfort"]) for r in IDS]),
        },
        "lock": tmp_path / "runs" / "human_test.json",
    }


def run(files):
    return score(**files, resamples=500)


def test_scores_blind_prefix_with_paired_margins(files):
    result = run(files)
    assert result["count"] == 4
    assert result["practice_excluded"] == 1
    truth = {r: frozenset(t) for r, t in HUMAN[1:]}
    reference = {r: frozenset(["durability"]) for r in truth}
    got = result["against_human"]
    assert {k: v for k, v in got["reference"].items() if k != "micro_f1_95ci"} == compare(
        truth, reference)[0]
    assert got["reference"]["micro_f1"] == 4 / 9
    low, high = got["reference"]["micro_f1_95ci"]
    assert low <= 4 / 9 <= high
    assert got["qwen"]["micro_f1"] == got["qwen"]["exact_match"] == 1
    assert got["qwen"]["micro_f1_95ci"] == [1, 1]
    assert got["student"]["micro_f1"] == 2 / 9
    assert result["against_reference"] == {
        "qwen": compare(reference, truth)[0],
        "student": compare(reference, {r: frozenset(["comfort"]) for r in truth})[0],
    }
    gap = result["differences"]["qwen_minus_student"]
    assert gap["micro_f1"] == pytest.approx(7 / 9)
    assert gap["micro_f1_95ci"][0] > 0 and gap["share_at_or_below_zero"] == 0
    assert set(result["differences"]) == {
        "reference_minus_qwen", "reference_minus_student", "qwen_minus_student"}
    assert result["labels_per_review"] == {
        "human": 1.25, "reference": 1, "qwen": 1.25, "student": 1}
    assert result["theme_counts"]["human"]["durability"] == 2
    assert result["theme_counts"]["human"]["value"] == 0  # the practice label
    assert "private" not in json.dumps(result)
    assert run(files) == result


@pytest.mark.parametrize("rows", [HUMAN[1:], [HUMAN[0], HUMAN[2]], HUMAN[::-1]])
def test_labels_must_be_a_split_prefix(files, rows):
    write(files["human"], rows)
    with pytest.raises(ValueError, match="order"):
        run(files)
    assert not files["lock"].exists()


def test_scored_labels_are_frozen_but_new_reviews_may_follow(files):
    run(files)
    write(files["human"], [*HUMAN, LATER])
    assert run(files)["count"] == 5
    assert json.loads(files["lock"].read_text(encoding="utf-8"))["count"] == 5
    # Practice labels sit outside the freeze.
    write(files["human"], [(IDS[0], ["switches"]), *HUMAN[1:], LATER])
    assert run(files)["count"] == 5
    for rows in ([HUMAN[0], (IDS[1], ["comfort"]), *HUMAN[2:], LATER], HUMAN):
        write(files["human"], rows)
        with pytest.raises(ValueError, match="changed after scoring"):
            run(files)
    write(files["human"], [*HUMAN, LATER])
    files["practice"].write_text(json.dumps({"review_ids": [IDS[0], IDS[3]]}), encoding="utf-8")
    with pytest.raises(ValueError, match="changed after scoring"):
        run(files)


def test_practice_file_is_optional_but_blind_labels_are_not(files):
    write(files["human"], HUMAN[:1])
    with pytest.raises(ValueError, match="No blind labels"):
        run(files)
    files["practice"].unlink()
    assert run(files)["count"] == 1


def test_outputs_must_cover_the_split(files):
    write(files["predictions"]["student"], [(r, ["comfort"]) for r in IDS[:-1]])
    with pytest.raises(ValueError, match="does not cover"):
        run(files)
    assert not files["lock"].exists()


@pytest.mark.parametrize("ids", [[IDS[0], IDS[0]], [IDS[-1]], ["unknown"], "bad", [123]])
def test_malformed_or_unlabeled_practice_ids_rejected(files, ids):
    files["practice"].write_text(json.dumps({"review_ids": ids}), encoding="utf-8")
    with pytest.raises(ValueError, match="Practice IDs"):
        run(files)
    assert not files["lock"].exists()


def test_replay_requires_exact_lock_and_preserves_legacy_format(files):
    with pytest.raises(ValueError, match="Missing blind label lock"):
        score(**files, verify_only=True, resamples=500)
    assert not files["lock"].exists()
    result = run(files)
    lock = files["lock"]
    legacy = json.loads(lock.read_text(encoding="utf-8"))
    legacy.pop("practice_sha256")
    lock.write_text(json.dumps(legacy), encoding="utf-8")
    original = lock.read_bytes()
    assert score(**files, verify_only=True, resamples=500) == result
    write(files["human"], [*HUMAN, LATER])
    with pytest.raises(ValueError, match="Unscored"):
        score(**files, verify_only=True, resamples=500)
    assert lock.read_bytes() == original


def test_hand_labels_cannot_be_prediction_logs(files):
    files["human"].write_text(json.dumps({
        "review_id": IDS[0], "themes": ["comfort"], "model": "unexpected",
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        run(files)
    files["human"] = files["reference"]
    with pytest.raises(ValueError, match="separate"):
        run(files)

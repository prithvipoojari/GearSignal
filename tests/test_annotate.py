import json

import pytest

from gearsignal.annotate import run


@pytest.fixture
def files(tmp_path):
    source = tmp_path / "blind.jsonl"
    rows = [
        {"review_id": f"private-{i}", "title": title, "text": text, "product_type": "mouse"}
        for i, (title, text) in enumerate([
            ("Double click", "The app crashes and my mouse clicks twice."),
            ("Nice fit", "The mouse feels comfortable in my hand."),
        ])
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return source, tmp_path / "labels.jsonl"


def test_pause_resume_and_validate(files, monkeypatch, capsys):
    answers = iter(["0", "1 software", "no_complaint software", "sensor_clicks, 1", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert run(*files) == {"count": 1, "total": 2}
    assert json.loads(files[1].read_text()) == {
        "review_id": "private-0", "themes": ["software", "sensor_clicks"]
    }
    assert "private-" not in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt: "no_complaint")
    assert run(*files) == {"count": 2, "total": 2}
    assert "Double click" not in capsys.readouterr().out
    assert run(*files)["count"] == 2
    assert len(files[1].read_text().splitlines()) == 2


def test_reject_prediction_or_unrelated_labels(files):
    source, output = files
    output.write_text('{"review_id":"private-1","themes":["comfort"]}\n')
    with pytest.raises(ValueError, match="in order"):
        run(source, output)
    output.write_text('{"review_id":"private-0","themes":["comfort"],"model":"qwen"}\n')
    with pytest.raises(ValueError, match="Invalid saved labels"):
        run(source, output)
    source.write_text(source.read_text().replace('"mouse"', '"mouse", "rating": 1'))
    with pytest.raises(ValueError, match="blind review"):
        run(source, output)


def test_resume_after_manual_edit_without_final_newline(files, monkeypatch):
    files[1].write_text('{"review_id":"private-0","themes":["software"]}')
    monkeypatch.setattr("builtins.input", lambda prompt: "12")
    assert run(*files)["count"] == 2
    assert json.loads(files[1].read_text().splitlines()[1])["themes"] == ["no_complaint"]

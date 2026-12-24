import gzip
import json
from pathlib import Path

import duckdb
import pytest

from gearsignal.ingest import META, REVIEWS, brand_of, ingest, type_of
from gearsignal.sampling import sample, verify
from gearsignal.schema import Labels


def archive(path: Path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def test_eligibility():
    assert brand_of("unknown", "Visit the Logitech G Store") == "Logitech"
    assert brand_of(None, "Steel Series") == "SteelSeries"
    assert brand_of("Hyper X") == "HyperX"
    assert brand_of("Accessories for Razer") is None
    assert type_of("Compact", ["Gaming Accessories", "Gaming Mice"]) == "mouse"
    assert type_of("RGB Gaming Keyboard", ["Keyboards, Mice & Accessories"]) == "keyboard"
    assert type_of("Gaming headset stand", []) is None
    assert type_of("USB cable for a Gaming Headset", []) is None
    assert type_of("Office Mouse", []) is None
    assert type_of("Gaming Mouse Pad", ["Gaming Mice"]) is None
    assert type_of("Wireless gaming mouse and keyboard", []) is None


def test_ingest(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    keyboard = dict(parent_asin="A", store="generic", details={"Brand": "CORSAIR"},
                    title="Gaming Keyboard", categories=[])
    headset = dict(parent_asin="B", store="Razer", title="Gaming Headset", categories=[])
    archive(raw / META, [keyboard, keyboard, headset, dict(keyboard, parent_asin="C",
                                                        title="Gaming mouse pad")])
    row = dict(parent_asin="A", user_id="private", title="Title", rating=3.0,
               timestamp=1640995200000, text="The keyboard stopped working after three weeks of very light use.")
    archive(raw / REVIEWS, [
        row, dict(row, text=row["text"].upper(), timestamp=1650000000000),
        dict(row, text="Too short"), dict(row, parent_asin="C"), dict(row, rating=0),
        dict(row, parent_asin="B", text="The headset is comfortable and the audio is clear even at night."),
        dict(row, text="La calidad del sonido es muy mala y el producto nunca ha funcionado bien."),
    ])
    assert ingest(tmp_path) == dict(metadata_rows=4, products=2, review_rows=7, joined=6,
                                    valid=5, long_enough=4, unique_text=3, english=2)
    with duckdb.connect() as db:
        result = db.execute("SELECT * FROM read_parquet(?) ORDER BY parent_asin",
                            [str(tmp_path / "reviews.parquet")])
        assert [col[0] for col in result.description] == [
            "review_id", "parent_asin", "brand", "product_type", "rating", "year", "title", "text"
        ]
        rows = result.fetchall()
        assert rows[0][2:6] == ("Corsair", "keyboard", 3, 2022)
        assert rows[0][-1] == row["text"]
        assert "private" not in str(rows)


def test_sampling(tmp_path):
    with duckdb.connect() as db:
        db.execute("""COPY (
            SELECT i::VARCHAR AS review_id, 'Title' AS title, 'Review ' || i AS text,
                   ['Corsair', 'Razer'][1+i%2] AS brand,
                   ['mouse', 'keyboard', 'headset'][1+i%3] AS product_type, 1+i%5 AS rating
            FROM range(20700) t(i)
        ) TO ? (FORMAT PARQUET)""", [str(tmp_path / "reviews.parquet")])
    manifest = sample(tmp_path)
    assert manifest["sizes"] == dict(dev=100, test=200, train=20_000, extra=100)
    assert verify(tmp_path) == manifest == sample(tmp_path)
    import csv
    with (tmp_path / "splits/strata.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 30
    assert {int(r["dev"]) for r in rows} == {3, 4}
    assert {int(r["test"]) for r in rows} == {6, 7}
    with pytest.raises(FileExistsError):
        sample(tmp_path, seed=17)
    (tmp_path / "splits/test.jsonl").write_text("")
    with pytest.raises(ValueError, match="Modified"):
        verify(tmp_path)
    (tmp_path / "reviews.parquet").write_bytes(b"changed corpus")
    with pytest.raises(ValueError, match="corpus"):
        verify(tmp_path)


@pytest.mark.parametrize("themes", [[], ["invalid"], ["comfort"] * 2, ["value", "no_complaint"]])
def test_label_constraints(themes):
    with pytest.raises(ValueError):
        Labels(themes=themes)

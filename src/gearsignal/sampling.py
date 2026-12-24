"""Deterministic, balanced sampling without replacement and with blind exports."""

import csv
import hashlib
import json
import tempfile
from pathlib import Path

import duckdb

from .schema import Review

SIZES = {"dev": 100, "test": 200, "train": 20_000, "extra": 100}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample(root: Path, seed: int = 42) -> dict:
    """Balance dev and test across observed brand x type x star strata.

    One per stratum per round, with a seeded tie-break between strata.
    The pseudo-label pool and the small Gemini extra are simple random samples.
    """
    output = root / "splits"
    with tempfile.TemporaryDirectory(dir=root) as tmp, duckdb.connect() as db:
        work = Path(tmp)
        db.execute("SET threads=4")
        db.execute("SET memory_limit='2GB'")
        db.execute("SET temp_directory=?", [str(work / "spill")])
        db.execute("""
            CREATE TEMP TABLE population AS
            SELECT review_id, brand, product_type, rating, sha256(review_id || ?) AS draw
            FROM read_parquet(?)
        """, [str(seed), str(root / "reviews.parquet")])
        count, distinct = db.execute("SELECT count(*),count(distinct review_id) FROM population").fetchone()
        if distinct != count or count < 300:
            raise ValueError("Need at least 300 unique reviews and no duplicate IDs")
        db.execute("""CREATE TEMP TABLE selected (
            review_id VARCHAR PRIMARY KEY, split VARCHAR, draw VARCHAR
        )""")
        for split, size in SIZES.items():
            if split in ("dev", "test"):
                order = "row_number() OVER (PARTITION BY brand, product_type, rating ORDER BY draw), draw"
            else:
                order = "draw"
            db.execute(f"""
                INSERT INTO selected
                SELECT review_id, ?, draw FROM population ANTI JOIN selected USING (review_id)
                ORDER BY {order} LIMIT ?
            """, [split, size])
        # No rating, brand, product title, year, author or split shown to taggers.
        sizes = {}
        for split in SIZES:
            result = db.execute("""
                SELECT r.review_id, r.title, r.text, r.product_type
                FROM read_parquet(?) r JOIN selected s USING (review_id)
                WHERE s.split=? ORDER BY s.draw
            """, [str(root / "reviews.parquet"), split])
            n = 0
            with (work / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                while batch := result.fetchmany(512):
                    for key, title, text, product in batch:
                        row = Review(review_id=key, title=title, text=text, product_type=product)
                        stream.write(row.model_dump_json() + "\n")
                        n += 1
            sizes[split] = n
        with (work / "strata.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["brand", "product_type", "stars", "population", "dev", "test"])
            writer.writerows(db.execute("""
                SELECT brand, product_type, rating, count(*),
                       count(*) FILTER (WHERE split='dev'), count(*) FILTER (WHERE split='test')
                FROM population LEFT JOIN selected USING(review_id)
                GROUP BY ALL ORDER BY ALL
            """).fetchall())
        manifest = {
            "seed": seed, "sizes": sizes, "population": count,
            "corpus_sha256": digest(root / "reviews.parquet"),
            "sha256": {name: digest(work / f"{name}.jsonl") for name in SIZES},
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if output.exists():
            if all((output / p.name).is_file() and digest(output / p.name) == digest(p)
                   for p in work.iterdir() if p.is_file()):
                return manifest
            raise FileExistsError("Preserve the existing splits and labels. Use a new data directory.")
        output.mkdir()
        for path in work.iterdir():
            if path.is_file():
                path.replace(output / path.name)
        return manifest


def verify(root: Path) -> dict:
    folder = root / "splits"
    manifest = json.loads((folder / "manifest.json").read_text())
    if digest(root / "reviews.parquet") != manifest["corpus_sha256"]:
        raise ValueError("The filtered corpus has changed since sampling")
    used = set()
    for name, maximum in SIZES.items():
        source = folder / f"{name}.jsonl"
        if digest(source) != manifest["sha256"][name]:
            raise ValueError(f"Modified split: {name}")
        with source.open(encoding="utf-8") as stream:
            n = 0
            for row in stream:
                key = json.loads(row)["review_id"]
                if key in used:
                    raise ValueError("Repeated review within or across splits")
                used.add(key)
                n += 1
        if n != manifest["sizes"][name] or n > maximum or (name in ("dev", "test") and n != maximum):
            raise ValueError(f"Invalid {name} size")
    return manifest

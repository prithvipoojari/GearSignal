"""Project only necessary JSON fields, spill joins to disk, then filter in batches."""

import json
import os
import re
import tempfile
from pathlib import Path

import duckdb
from lingua import Language, LanguageDetectorBuilder

from .schema import BRANDS

META = "meta_Electronics.jsonl.gz"
REVIEWS = "Electronics.jsonl.gz"
BRAND = re.compile(r"^(?:visit the )?(corsair|logitech|razer|steel\s*series|hyper\s*x)\b", re.I)
EXCLUDE = re.compile(
    r"\b(mouse\s*(pads?|mats?|bungees?|feet|skates|docks?)|gaming surface|"
    r"keycap set|keycaps for|wrist rest for|headset (stands?|holders?|hangers?|adapters?)|"
    r"replacement|ear\s*(pads?|cushions?)|kitty ears|laptops?|desktops?|power suppl(y|ies)|"
    r"carrying case|extension cable|keyboards? (covers?|cases?)|grip tape|microphone for|"
    r"(adapter|adaptor|stand|grip|cable|battery|feet|battlelight) for|mice feet|"
    r"keycap kit|keypad|earbuds?|headphone adapter|labtec|cehensy|irealist|ideazon)\b"
)
PRODUCTS = {
    "mouse": r"\b(mouse|mice)\b",
    "keyboard": r"\bkeyboards?\b",
    "headset": r"\bheadsets?\b",
}


def brand_of(*values: str | None) -> str | None:
    for value in values:
        match = BRAND.match((value or "").strip())
        if match:
            key = re.sub(r"\s+", "", match[1].lower())
            return next(b for b in BRANDS if b.lower() == key)
    return None


def type_of(title: str, categories: list[str]) -> str | None:
    name = title.lower()
    path = " / ".join(x.lower() for x in categories if x)
    if not re.search(r"\b(gaming|gamer[s]?|esports)\b", name + " " + path):
        return None
    if EXCLUDE.search(name) or re.search(r"mouse pads|headset stands|keycaps", path):
        return None
    # A generic parent such as "Keyboards, Mice & Accessories" is ambiguous.
    for source in [name, *reversed(path.split(" / "))]:
        choices = [k for k, regex in PRODUCTS.items() if re.search(regex, source)]
        if choices:
            return choices[0] if len(choices) == 1 else None
    return None


def _metadata(db: duckdb.DuckDBPyConnection, source: Path, dest: Path) -> dict:
    db.execute("""
        CREATE TEMP TABLE catalog AS
        SELECT parent_asin, title, categories, store, brand,
               json_extract_string(details, '$.Brand') AS detail_brand
        FROM read_json(?, format='newline_delimited', compression='gzip', columns={
            parent_asin: 'VARCHAR', title:'VARCHAR', store:'VARCHAR',
            brand:'VARCHAR', categories:'VARCHAR[]', details:'JSON'
        })
    """, [str(source)])
    count = db.execute("SELECT count(*) FROM catalog").fetchone()[0]
    candidates = db.execute("""
        SELECT parent_asin, title, categories, store, brand, detail_brand
        FROM catalog WHERE parent_asin <> '' AND title <> ''
        AND regexp_matches(lower(concat_ws(' ',store,brand,detail_brand)),
                           'corsair|logitech|razer|steel|hyper')
        ORDER BY parent_asin, title, store, brand, detail_brand
    """).fetchall()
    db.execute("DROP TABLE catalog")
    products = {}
    for asin, title, categories, store, brand, detail in candidates:
        canonical = brand_of(brand, detail, store)
        kind = type_of(title, categories or [])
        if canonical and kind:
            products.setdefault(asin, (asin, canonical, kind, title))
    if not products:
        raise ValueError("No qualifying gaming products. Check metadata and filters.")
    db.execute("""CREATE TEMP TABLE products (
        parent_asin VARCHAR PRIMARY KEY, brand VARCHAR, product_type VARCHAR, product_title VARCHAR
    )""")
    db.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", list(products.values()))
    db.execute("COPY products TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(dest)])
    return {"metadata_rows": count, "products": len(products)}


def _join(db, source, staging, counts):
    # Null rows are cheap in Parquet. They preserve the input denominator without
    # a second scan through 6+ GB of compressed JSON. No reviewer field is read.
    db.execute("""
        COPY (
            SELECT p.parent_asin,
                   IF(p.parent_asin IS NOT NULL,r.rating,NULL) AS rating,
                   IF(p.parent_asin IS NOT NULL,r.timestamp,NULL) AS ts,
                   IF(p.parent_asin IS NOT NULL,r.title,NULL) AS title,
                   IF(p.parent_asin IS NOT NULL,r.text,NULL) AS body
            FROM read_json(?, format='newline_delimited', compression='gzip', columns={
                parent_asin:'VARCHAR', title:'VARCHAR', text:'VARCHAR',
                timestamp:'BIGINT', rating:'DOUBLE'
            }) r LEFT JOIN products p USING (parent_asin)
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [str(source), str(staging)])
    counts["review_rows"], counts["joined"] = db.execute(
        "SELECT count(*), count(parent_asin) FROM read_parquet(?)", [str(staging)]
    ).fetchone()
    db.execute(r"""
        CREATE TEMP TABLE matched AS
        SELECT parent_asin, rating::INTEGER AS rating, ts,
               year(epoch_ms(ts))::INTEGER AS year,
               trim(coalesce(title,'')) AS title,
               trim(regexp_replace(regexp_replace(body, '<[^>]*>', ' ', 'g'),
                                   '\s+', ' ', 'g')) AS text
        FROM read_parquet(?)
        WHERE parent_asin IS NOT NULL AND body IS NOT NULL
          AND ts BETWEEN 0 AND 1704067199999 AND rating IN (1,2,3,4,5)
    """, [str(staging)])
    counts["valid"], counts["long_enough"] = db.execute("""
        SELECT count(*), count(*) FILTER (WHERE length(text) >= 40 AND len(string_split(text,' ')) >= 8)
        FROM matched
    """).fetchone()
    db.execute("""
        CREATE TEMP TABLE dedup AS
        SELECT sha256(lower(m.text)) AS review_id, m.parent_asin, p.brand, p.product_type,
               m.rating, m.year, m.title, m.text
        FROM matched m JOIN products p USING (parent_asin)
        WHERE length(m.text) >= 40 AND len(string_split(m.text,' ')) >= 8
        QUALIFY row_number() OVER (
            PARTITION BY sha256(lower(m.text)) ORDER BY ts, m.parent_asin, m.title, m.rating, m.text
        ) = 1
    """)
    db.execute("DROP TABLE matched")
    counts["unique_text"] = db.execute("SELECT count(*) FROM dedup").fetchone()[0]
    print(json.dumps(counts), flush=True)


def _english(db, dest, counts):
    detector = LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()
    # Language detection uses bounded batches. DuckDB holds the text and the
    # final semi-join only needs a stream of IDs.
    ids = dest.with_name("english.txt")
    cursor = db.execute("SELECT review_id, left(text, 350) FROM dedup")
    total = 0
    with ids.open("w", encoding="ascii") as f:
        while rows := cursor.fetchmany(4096):
            languages = detector.detect_languages_in_parallel_of([r[1] for r in rows])
            for (key, _), lang in zip(rows, languages, strict=True):
                if lang == Language.ENGLISH:
                    f.write(key + "\n")
                    total += 1
    if not total:
        raise ValueError("No English reviews passed the checks.")
    db.execute("""
        COPY (
            SELECT * FROM dedup SEMI JOIN
                read_csv(?, header=false, columns={review_id:'VARCHAR'}) USING (review_id)
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [str(ids), str(dest)])
    counts["english"] = total


def ingest(root: Path, *, products_only: bool = False, reuse_products: bool = False) -> dict:
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp, duckdb.connect() as db:
        work = Path(tmp)
        db.execute("SET threads=4")
        db.execute("SET enable_progress_bar=false")
        db.execute("SET memory_limit='3GB'")
        db.execute("SET preserve_insertion_order=false")
        db.execute("SET temp_directory=?", [str(work / "spill")])
        catalog = root / "products.parquet"
        audit = root / "metadata_counts.json"
        if reuse_products:
            counts = json.loads(audit.read_text())
            db.execute("CREATE TEMP TABLE products AS FROM read_parquet(?)", [str(catalog)])
        else:
            counts = _metadata(db, root / "raw" / META, work / "products.parquet")
            os.replace(work / "products.parquet", catalog)
            audit.write_text(json.dumps(counts, indent=2))
        print(json.dumps(counts), flush=True)
        if products_only:
            return counts
        _join(db, root / "raw" / REVIEWS, work / "matched.parquet", counts)
        _english(db, work / "reviews.parquet", counts)
        os.replace(work / "reviews.parquet", root / "reviews.parquet")
        (root / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
        return counts

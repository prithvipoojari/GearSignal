"""Offline top-complaints lookup over the public report only.

Understands a single brand, product type and optional 'in YYYY' or 'since YYYY'
suffix. No comparisons or free-form SQL. Shares use all reviews in the selected
group and can overlap. Ambiguous date ranges fail closed when years are hidden.
"""

import re
from pathlib import Path

import duckdb

from .schema import BRANDS, THEMES

PRODUCTS = {
    "mouse": "mouse", "mice": "mouse", "keyboard": "keyboard",
    "keyboards": "keyboard", "headset": "headset", "headsets": "headset",
}
BRAND_MAP = {brand.lower(): brand for brand in BRANDS}
COMPLAINTS = tuple(key for key in THEMES if key != "no_complaint")
END_YEAR = 2023
HELP = (
    "Ask for top complaints with one optional brand, product type and date. "
    "Try 'Top complaints for Razer mice in 2022' or "
    "'What do headset buyers complain about most since 2021?'"
)


def _parse(question: str) -> tuple[str | None, str | None, int | None, int | None]:
    text = " ".join(question.lower().split()).removesuffix("?").strip()
    year = since = None
    date = re.search(r" (in|since) (\d{4})$", text)
    if date:
        text = text[:date.start()]
        number = int(date[2])
        if not 1970 <= number <= END_YEAR:
            raise ValueError("Choose a year within the dataset, through 2023.")
        if date[1] == "since":
            since = number
        else:
            year = number
    for pattern in (
        r"what do (?:(.+) )?(?:buyers|users|owners|reviewers|gamers) complain about(?: the)? most",
        r"(?:what are (?:the )?)?(?:top|biggest|most common) complaints(?: (?:about|for|with) (.+))?",
        r"(?:what are (?:the )?)?(?:top|biggest|most common) (.+) complaints",
    ):
        if match := re.fullmatch(pattern, text):
            break
    else:
        raise ValueError(HELP)
    brand = product = None
    for token in (match[1] or "").split():
        if token in BRAND_MAP and not brand:
            brand = BRAND_MAP[token]
        elif token in PRODUCTS and not product:
            product = PRODUCTS[token]
        elif token != "gaming":
            raise ValueError(HELP)
    return brand, product, year, since


def answer(question: str, csv_path: Path) -> dict:
    """Return up to three nonzero themes, ranked by count then theme name."""
    brand, product, year, since = _parse(question)
    if not csv_path.is_file():
        raise ValueError("Build the full trend report before asking questions.")
    # Only the fixed vocabulary supplies identifiers. Bind every filter as data.
    sums = ", ".join(f"sum({key}_count::BIGINT)" for key in COMPLAINTS)
    with duckdb.connect() as db:
        db.execute("BEGIN TRANSACTION READ ONLY")
        row = db.execute(f"""
            WITH trends AS (
                SELECT * REPLACE (year::INT AS year, reviews::BIGINT AS reviews)
                FROM read_csv($path, header=true, all_varchar=true)
                WHERE brand IS NOT DISTINCT FROM $brand
                  AND product_type IS NOT DISTINCT FROM $product
            ), coverage AS (
                SELECT count(*) FILTER (WHERE year IS NULL),
                       max(reviews) FILTER (WHERE year IS NULL),
                       sum(reviews) FILTER (WHERE year IS NOT NULL),
                       count(year) - count(DISTINCT year)
                FROM trends
            ), picked AS (
                SELECT count(*), sum(reviews), {sums}
                FROM trends
                WHERE CASE WHEN $since::INT IS NULL THEN year IS NOT DISTINCT FROM $year
                           ELSE year >= $since END
            )
            SELECT * FROM coverage CROSS JOIN picked
        """, {"path": str(csv_path.resolve()), "brand": brand, "product": product,
              "year": year, "since": since}).fetchone()
        totals, total, annual, duplicates, selected, n, *counts = row
        # Summing the public years can omit a small final year. In that case
        # use one exact, thresholded window from the same report build.
        if since and totals and selected < END_YEAR - since + 1 and annual != total:
            windows = csv_path.with_name("since.csv")
            if not windows.is_file():
                raise ValueError("Suppressed years may affect this range. Rebuild the report.")
            matches, full_n, *full_counts = db.execute(f"""
                SELECT count(*), sum(reviews::BIGINT), {sums}
                FROM read_csv(?, header=true, all_varchar=true)
                WHERE brand IS NOT DISTINCT FROM ? AND product_type IS NOT DISTINCT FROM ?
                  AND start_year::INT = ?
            """, [str(windows.resolve()), brand, product, since]).fetchone()
            if not matches:
                raise ValueError("No published group. It may be absent or below the reporting threshold.")
            if matches != 1 or not (n or 0) <= full_n <= total:
                raise ValueError("Inconsistent multi-year table. Rebuild the report.")
            n, counts = full_n, full_counts
    if not n or not totals:
        raise ValueError("No published group. It may be absent or below the reporting threshold.")
    if duplicates or totals != 1 or (annual or 0) > total or any(not 0 <= c <= n for c in counts):
        raise ValueError("Inconsistent trend table. Rebuild the report.")
    ranked = sorted(zip(COMPLAINTS, counts, strict=True), key=lambda pair: (-pair[1], pair[0]))
    return {
        "brand": brand, "product_type": product, "year": year, "since": since, "reviews": n,
        "themes": [
            {"theme": theme, "count": hits, "share": hits / n}
            for theme, hits in ranked[:3] if hits
        ],
    }

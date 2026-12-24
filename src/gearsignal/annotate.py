"""Blind terminal labeling for the small dev and test samples."""

import argparse
from pathlib import Path

from .schema import THEMES, Labels, Review

NUMBERS = {str(i): theme for i, theme in enumerate(THEMES, 1)}


class _Entry(Labels):
    review_id: str


def _ask(review: Review) -> _Entry | None:
    # Avoid interpreting terminal control characters embedded in review text.
    for text in (review.title, review.text):
        print("".join(c if c.isprintable() else " " for c in text))
    menu = [f"{i:>2} {name:<16}" for i, name in NUMBERS.items()]
    for offset in range(0, len(menu), 3):
        print("  ".join(menu[offset:offset + 3]))
    while True:
        try:
            answer = input("Theme numbers or names, separated by spaces or commas (q to pause) > ")
        except (EOFError, KeyboardInterrupt):
            return None
        answer = answer.strip().lower()
        if answer == "q":
            return None
        choices = answer.replace(",", " ").split()
        try:
            return _Entry(review_id=review.review_id, themes=[NUMBERS.get(c, c) for c in choices])
        except ValueError:
            print("Choose one or more distinct themes. Use no_complaint alone.")


def run(source: Path, output: Path) -> dict:
    """Resume an ordered sample and save each validated answer immediately."""
    if source.resolve() == output.resolve():
        raise ValueError("Use a separate file for labels")
    try:
        with source.open(encoding="utf-8-sig") as stream:
            reviews = [Review.model_validate_json(line) for line in stream]
    except ValueError:
        raise ValueError("Expected blind review inputs with no label fields") from None
    if not reviews or len({r.review_id for r in reviews}) != len(reviews):
        raise ValueError("The sample must contain unique reviews")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a+", encoding="utf-8") as saved:
        saved.seek(0)
        done = 0
        separator = ""
        for line in saved:
            try:
                entry = _Entry.model_validate_json(line)
            except ValueError:
                raise ValueError(f"Invalid saved labels on line {done + 1}") from None
            if done >= len(reviews) or entry.review_id != reviews[done].review_id:
                raise ValueError("Saved labels do not match this sample in order")
            separator = "" if line.endswith("\n") else "\n"
            done += 1
        for review in reviews[done:]:
            print(f"\nReview {done + 1} of {len(reviews)} ({review.product_type})")
            answer = _ask(review)
            if answer is None:
                break
            saved.write(separator + answer.model_dump_json() + "\n")
            saved.flush()
            separator = ""
            done += 1
    return {"count": done, "total": len(reviews)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    progress = run(args.source, args.output)
    print(f"Saved {progress['count']} of {progress['total']} reviews.")

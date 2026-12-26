"""Commands run from the repository root. All private artifacts stay under data/ and runs/."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="gearsignal", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--references", type=Path, help="Directory with dev.jsonl and test.jsonl")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download").add_argument("--check", action="store_true")
    commands.add_parser("prepare", help="Filter both archives and export locked splits")
    commands.add_parser("sample", help="Export splits from existing reviews.parquet")
    tag = commands.add_parser("tag")
    tag.add_argument("provider", choices=["qwen", "gemini"])
    tag.add_argument("split", choices=["dev", "test", "train", "extra"])
    tag.add_argument("--rpm", type=float)
    commands.add_parser("fit")
    commands.add_parser("score").add_argument("split", choices=["dev", "test"])
    commands.add_parser("audit", help="Score test outputs against blind hand labels").add_argument(
        "--manual", type=Path, help="Directory with test.jsonl and optional calibration.json")
    report_cmd = commands.add_parser("report")
    report_cmd.add_argument("--trends", action="store_true")
    report_cmd.add_argument("--offline", action="store_true",
                            help="Require cached results and existing locks. No inference or run writes.")
    report_cmd.add_argument("--manual", type=Path,
                            help="Directory used for a saved audit (defaults to data/manual)")
    commands.add_parser("local", help="Run all frozen local experiments, score and generate the site")
    commands.add_parser("ask").add_argument("question")
    args = parser.parse_args()
    root = args.data
    cmd = args.command
    if cmd == "download":
        from .download import fetch

        preflight = fetch(root / "raw", check_only=args.check)
        if args.check:
            print(json.dumps(preflight, indent=2))
        return
    if cmd in ("prepare", "sample"):
        from . import report, sampling
        from .ingest import ingest

        if cmd == "prepare":
            if (root / "splits").exists():
                parser.error("Existing splits found. Use sample to verify or choose a new data directory.")
            counts = ingest(root)
            report.build(None, None, {}, None, 50, Path("docs"), counts)
        result = sampling.sample(root)
    elif cmd == "ask":
        from .ask import answer

        result = answer(args.question, Path("docs/trends.csv"))
    else:
        from .experiment import Experiment

        exp = Experiment(root, args.runs, references=args.references)
        if cmd == "tag":
            result = exp.tag(args.provider, args.split, args.rpm)
        elif cmd == "score":
            result = exp.score(args.split)
        elif cmd == "audit":
            result = exp.audit(args.manual or root / "manual")
        elif cmd == "fit":
            result = exp.fit()
        else:
            if cmd == "local":
                for split in ("dev", "test", "train"):
                    print(f"Running Qwen on {split}", flush=True)
                    print(json.dumps(exp.tag("qwen", split)), flush=True)
                print(json.dumps(exp.fit()), flush=True)
                page = exp.publish(trends=True)
            else:
                page = exp.publish(trends=args.trends, offline=args.offline, manual=args.manual)
            result = {"models": list(page["results"]), "trend_groups": len(page["groups"]),
                      "tagger": page["tagger"], "audited_reviews": page.get("audit", {}).get("count")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

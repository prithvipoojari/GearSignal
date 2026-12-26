"""Lock a benchmark, run the providers independently, and export measured results."""

import json
from pathlib import Path

from . import audit, evaluation, llm, report, sampling

MINIMUM = 50


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ids(source):
    with source.open(encoding="utf-8") as f:
        return {json.loads(line)["review_id"] for line in f}


class Experiment:
    def __init__(self, data=Path("data"), runs=Path("runs"), docs=Path("docs"),
                 references=None):
        self.data, self.runs, self.docs = data, runs, docs
        self.splits = data / "splits"
        self.references = references or data / "reference"
        self.manifest = sampling.verify(data)
        self.runs.mkdir(exist_ok=True, parents=True)

    def source(self, split):
        return self.splits / f"{split}.jsonl"

    def lock(self):
        """Require an unchanged protocol for any job touching test or training."""
        protocol = {
            "prompt": llm.prompt_hash(),
            "guide": sampling.digest(Path("LABELING.md")),
            "student": sampling.digest(Path(__file__).with_name("student.py")),
            "corpus": self.manifest["corpus_sha256"],
            "splits": self.manifest["sha256"],
        }
        lock = self.runs / "protocol.json"
        if lock.exists():
            if read(lock) != protocol:
                raise ValueError("Frozen benchmark changed. Keep the test set out of tuning.")
        else:
            save(lock, protocol)
        reference = self.references / "test.jsonl"
        if reference.is_file():
            self._freeze_test_reference(reference)
        return protocol

    def _freeze_test_reference(self, reference):
        lock = self.runs / "reference_test.json"
        fingerprint = {"sha256": sampling.digest(reference)}
        if lock.exists() and read(lock) != fingerprint:
            raise ValueError("Test reference changed after freezing. Keep the original results.")
        if not lock.exists():
            if ids(self.source("test")) != set(evaluation.read_labels(reference, max_records=200)):
                raise ValueError("Incomplete test reference")
            save(lock, fingerprint)

    def tag(self, provider, split, rpm=None):
        allowed = {"qwen": {"dev", "test", "train"}, "gemini": {"test", "extra"}}
        if split not in allowed.get(provider, set()):
            raise ValueError("Unsupported provider or split")
        if split != "dev" or (self.runs / "protocol.json").exists():
            self.lock()
        folder = self.runs if split != "dev" else self.runs / llm.prompt_hash()[:12]
        out = folder / f"{provider}_{split}.jsonl"
        n = self.manifest["sizes"][split]
        return llm.run(provider, self.source(split), out, n, rpm=rpm)

    def fit(self):
        from . import student

        self.lock()
        meta = read(self.runs / "qwen_train.metrics.json")
        if (meta["model"] != llm.MODELS["qwen"] or meta["prompt_hash"] != llm.prompt_hash()
                or meta["count"] != self.manifest["sizes"]["train"]):
            raise ValueError("Training labels are incomplete or from another configuration")
        with (self.runs / "qwen_train.jsonl").open(encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line)
                if row["model"] != meta["model"] or row["prompt_hash"] != meta["prompt_hash"]:
                    raise ValueError("Mixed training runs")
        excluded = ids(self.source("dev")) | ids(self.source("test"))
        model = self.runs / "classifier.joblib"
        train = student.train(self.source("train"), self.runs / "qwen_train.jsonl", model, excluded)
        for split in ("dev", "test"):
            student.predict(self.source(split), model, self.runs / f"student_{split}.jsonl")
        return train

    def _predictions(self, split):
        """Map each completed tagger run on a split to its predictions and run summary."""
        target = self.manifest["sizes"][split]
        found = {}
        for model in report.TAGGERS:
            folder = self.runs
            if split == "dev" and model == "qwen":
                folder = self.runs / llm.prompt_hash()[:12]
            preds = folder / f"{model}_{split}.jsonl"
            metrics = preds.with_suffix(".metrics.json")
            if not metrics.exists():
                continue
            summary = read(metrics)
            if summary["count"] != target:
                raise ValueError("Incomplete prediction run")
            if model != "student" and (
                summary["prompt_hash"] != llm.prompt_hash() or summary["model"] != llm.MODELS[model]
            ):
                raise ValueError("Model run does not match frozen settings")
            found[model] = preds, summary
        return found

    def score(self, split="test", *, persist=True):
        if split not in ("dev", "test"):
            raise ValueError("Score dev or test only")
        if split == "test":
            self.lock()
        reference = self.references / f"{split}.jsonl"
        target = self.manifest["sizes"][split]
        if ids(self.source(split)) != set(evaluation.read_labels(reference, max_records=target)):
            raise ValueError(f"Reference IDs differ from {split} sample")
        results = {}
        for model, (preds, summary) in self._predictions(split).items():
            mistakes = preds.with_name(f"{model}_{split}.errors.jsonl") if persist else None
            scores = evaluation.evaluate(reference, preds, expected_count=target, errors=mistakes)
            results[model] = {**scores, "metrics": summary}
        if not results:
            raise ValueError("No completed predictions available for this split")
        if persist:
            save(self.runs / f"{split}_scores.json", results)
        return results

    def _score_audit(self, manual, *, verify_only):
        runs = {model: preds for model, (preds, _) in self._predictions("test").items()}
        return audit.score(
            manual / "test.jsonl", manual / "calibration.json",
            self.source("test"), self.references / "test.jsonl", runs,
            self.runs / "human_test.json", verify_only=verify_only,
        )

    def audit(self, manual):
        """Score the frozen test runs and reference against blind hand labels."""
        self.lock()
        result = self._score_audit(manual, verify_only=False)
        save(self.runs / "audit_test.json", result)
        return result

    def _locked_audit(self, manual):
        """Never publish a stale summary or silently extend the human label lock."""
        summary = self.runs / "audit_test.json"
        lock = self.runs / "human_test.json"
        if not summary.exists() and not lock.exists():
            return None
        if not all(path.is_file() for path in (summary, lock, manual / "test.jsonl")):
            raise ValueError("Incomplete audit. Check the manual labels, lock and saved scores.")
        current = self._score_audit(manual, verify_only=True)
        if current != read(summary):
            raise ValueError("Saved audit does not match the locked inputs. Run audit again.")
        return current

    def _complete_qwen(self, reviews, predictions, n):
        """Reuse identical frozen predictions, including their measured timing."""
        import duckdb

        # Place known records at the front so the normal resume path rechecks
        # every title/body fingerprint, prompt, model, ID and Pydantic label.
        source = self.runs / "corpus.jsonl"
        previous = [
            self.runs / llm.prompt_hash()[:12] / "qwen_dev.jsonl",
            self.runs / "qwen_test.jsonl",
            self.runs / "qwen_train.jsonl",
        ]
        if not predictions.exists():
            tmp = predictions.with_suffix(".partial")
            with tmp.open("w", encoding="utf-8") as sink:
                index = 0
                for completed in previous:
                    with completed.open(encoding="utf-8") as rows:
                        for line in rows:
                            index += 1
                            row = json.loads(line)
                            row["index"] = index
                            sink.write(json.dumps(row) + "\n")
            tmp.replace(predictions)
        with duckdb.connect() as db:
            db.execute("SET threads=2")
            db.execute("""COPY (
                SELECT r.review_id, title, text, product_type
                FROM read_parquet(?) r LEFT JOIN read_json(?, format='newline_delimited',
                    columns={review_id:'VARCHAR', 'index':'INT'}) p USING(review_id)
                ORDER BY p.index NULLS LAST, r.review_id
            ) TO ? (FORMAT JSON)""", [str(reviews), str(predictions), str(source)])
        llm.run("qwen", source, predictions, n)

    def _check_cached_trends(self, name, predictions, n):
        """Validate cached settings and test labels before the full review join."""
        metrics = predictions.with_suffix(".metrics.json")
        if not (predictions.is_file() and metrics.is_file()):
            raise ValueError("Offline trends need completed predictions and timing metrics")
        summary = read(metrics)
        if name == "qwen":
            identity = {"model": llm.MODELS[name], "prompt_hash": llm.prompt_hash()}
        else:
            from .student import MODEL_NAME

            identity = {"model": MODEL_NAME}
        if summary["count"] != n or not identity.items() <= summary.items():
            raise ValueError("Cached trend run does not match the frozen settings")
        test = evaluation.read_labels(self.runs / f"{name}_test.jsonl")
        with predictions.open(encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line)
                if name == "qwen" and not identity.items() <= row.items():
                    raise ValueError("Mixed Qwen runs in cached trend predictions")
                expected = test.pop(row["review_id"], None)
                if expected is not None and set(row["themes"]) != expected:
                    raise ValueError("Cached trend predictions differ from the test run")
        if test:
            raise ValueError("Cached trend predictions are missing test reviews")

    def publish(self, trends=False, *, manual=None, offline=False):
        """Export only aggregates. Choose the faster feasible local method on development."""
        if offline and not all((self.runs / f).is_file() for f in ("protocol.json", "reference_test.json")):
            raise ValueError("Offline reports require an existing benchmark and test reference lock")
        results = self.score(persist=not offline)
        verified = self._locked_audit(manual or self.data / "manual")
        name, reviews, predictions = None, None, None
        if trends:
            dev = self.score("dev", persist=not offline)
            if not {"student", "qwen"} <= dev.keys():
                raise ValueError("Both local taggers need development scores before trend selection")
            reviews = self.data / "reviews.parquet"
            n = self.manifest["population"]
            hours = n / dev["qwen"]["metrics"]["reviews_per_minute"] / 60
            # Allocate one overnight run. Gemini is reserved for the capped comparison.
            name = "student"
            if hours <= 8 and dev["qwen"]["macro_f1"] > dev["student"]["macro_f1"] + 0.02:
                name = "qwen"
            predictions = self.runs / f"{name}_all.jsonl"
            if offline:
                self._check_cached_trends(name, predictions, n)
            else:
                save(self.runs / "selection.json", {
                    "tagger": name, "projected_qwen_hours": hours,
                    "dev_macro_f1": {k: v["macro_f1"] for k, v in dev.items()},
                })
                if name == "student":
                    from . import student

                    student.predict(reviews, self.runs / "classifier.joblib", predictions)
                else:
                    self._complete_qwen(reviews, predictions, n)
        return report.build(reviews, predictions, results, name, MINIMUM, self.docs,
                            read(self.data / "counts.json"), audit=verified)

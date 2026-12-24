"""Lock a benchmark, run the providers independently, and export measured results."""

import json
from pathlib import Path

from . import evaluation, llm, report, sampling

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

    def score(self, split="test"):
        if split not in ("dev", "test"):
            raise ValueError("Score dev or test only")
        if split == "test":
            self.lock()
        reference = self.references / f"{split}.jsonl"
        target = self.manifest["sizes"][split]
        if ids(self.source(split)) != set(evaluation.read_labels(reference, max_records=target)):
            raise ValueError(f"Reference IDs differ from {split} sample")
        results = {}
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
            mistakes = folder / f"{model}_{split}.errors.jsonl"
            scores = evaluation.evaluate(reference, preds, expected_count=target, errors=mistakes)
            results[model] = {**scores, "metrics": summary}
        if not results:
            raise ValueError("No completed predictions available for this split")
        save(self.runs / f"{split}_scores.json", results)
        return results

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

    def publish(self, trends=False):
        """Export only aggregates. Choose the faster feasible local method on development."""
        results = self.score()
        name, reviews, predictions = None, None, None
        if trends:
            from . import student

            dev = self.score("dev")
            if not {"student", "qwen"} <= dev.keys():
                raise ValueError("Both local taggers need development scores before trend selection")
            reviews = self.data / "reviews.parquet"
            n = self.manifest["population"]
            hours = n / dev["qwen"]["metrics"]["reviews_per_minute"] / 60
            # Allocate one overnight run. Gemini is reserved for the capped comparison.
            name = "student"
            if hours <= 8 and dev["qwen"]["macro_f1"] > dev["student"]["macro_f1"] + 0.02:
                name = "qwen"
            save(self.runs / "selection.json", {
                "tagger": name, "projected_qwen_hours": hours,
                "dev_macro_f1": {k: v["macro_f1"] for k, v in dev.items()},
            })
            predictions = self.runs / f"{name}_all.jsonl"
            if name == "student":
                student.predict(reviews, self.runs / "classifier.joblib", predictions)
            else:
                self._complete_qwen(reviews, predictions, n)
        return report.build(reviews, predictions, results, name, MINIMUM, self.docs,
                            read(self.data / "counts.json"))

# Experiment log

I designed GearSignal’s development workflow and tests to measure how well automated complaint tags match a person’s judgments and how much inference time a CPU classifier can save. Gaming peripheral reviews provide the test case.

## Label provenance

I reserved 100 reviews for development and 200 for held-out testing. The [guide](LABELING.md) defines the same multi-label task for the original AI annotations and my blind audit.

| Purpose | Who assigned the labels | How they were used |
|---|---|---|
| 100 development reviews | One AI agent | Check prompts and select a local model using development macro F1 and a time budget. |
| 200 held-out reviews | Two other AI agents, one for reviews 1–100 and one for 101–200 | Score both models against one reference annotation per review. |
| 20,000 separate training reviews | Qwen3 4B | Train the TF-IDF and logistic regression student. |
| 50 reviews from the first test batch | I labeled reviews 11–60 blind after 10 practice reviews with feedback. | Rescore both models and the original AI references against my decisions. |

The agents read the title, review body and device type and applied the guide case by case without seeing the evaluated models’ predictions. Validation checked label syntax and allowed combinations. Each agent worked on a different batch, so the study has no independent second AI annotation of the same review.

The two 100-row batches, concatenated in test order, match the 200 reference decisions used for scoring. The review order matches the held-out split, and the reference file matches the fingerprint frozen before Qwen test inference.

## Acceptance criteria

| Stage | Evidence needed |
|---|---|
| 1 · Data | Both official archives checked against disk space. Parquet products and reviews, counts through every filter, 100 dev and 200 held-out cases, zero split overlap. |
| 2 · Labels and taggers | Complete validated references under one guide. Invalid model JSON rejected. Scoring agrees with a separate scikit-learn calculation. |
| 3 · Experiments | Paired scores over exactly 200 held-out cases per measured model, throughput, private error rows and examples. Report Gemini cost only after a metered call. |
| 4 · Trends and release | One prediction per eligible review, at least 50 reviews per published group, aggregate charts and CSV, CI and Pages verified. |
| 5 · Optional query | A constrained question returns ranked complaint counts, shares and sample size from read-only SQL. Unsafe and incomplete requests fail closed. |

## What broke and what changed

| Observation | Action | Check |
|---|---|---|
| Earlier dataset links returned HTTP 404. | Read the current Electronics links on the McAuley Lab site. | HEAD returned 1,312,900,427 bytes of metadata and 6,474,438,619 bytes of reviews. The drive initially had 53,039,964,160 bytes free. |
| The raw metadata sample had no top-level brand. | Support the nested Brand field and the store alongside a top-level brand. | A synthetic fixture covers a recognized brand with a generic store. |
| The first 304 product matches included a battery for a headset, a keycap kit and a mouse grip. | Tighten title and accessory exclusions before sampling. | 287 parent ASINs remain across 13 observed brand and product pairs. |
| The local model service was unavailable. | Verify a portable Windows Ollama release and use loopback with project-local model storage. | Ollama recognized the RTX 4060 Laptop GPU with 8 GiB VRAM. |
| Terminal encoding interfered with inspecting Unicode product titles. | Use UTF-8 for data files and Python UTF-8 mode for inspection. | Product checks completed with international titles. |
| A logistic regression solver produced deprecation warnings on the installed library. | Use LBFGS and handle constant classes explicitly. | Tests run with warnings treated as errors. |
| The first end-to-end test double omitted the retry argument. | Match the live request signature. | 72 local tests passed, including the full synthetic pipeline. |
| No Gemini key was configured during the initial run. | Keep the cloud runs separate and cap them to the test and extra splits. | Offline tests verify pricing, usage, retry accounting and rejection of unsupported splits. |
| On three invented checks, Qwen tagged a negated issue and missed wear on a mouse wheel. | Before sampling, clarify the positive-review decision and require both the affected function and durability for failures after use. | The revised prompt handled all three checks as intended. They are excluded from the benchmark. |
| Windows Git detected different directory ownership during setup. | Reinitialize the empty repository under its owner, preserving the empty original locally. | The first [Actions run](https://github.com/prithvipoojari/GearSignal/actions/runs/51503500550) passed on Windows and Linux. |
| On the development split, the model returned both `switches` and `no_complaint` for a broken key on an otherwise liked board. Repeating the request produced the same contradiction. | Reject the output. On a retry, ask one Boolean question per complaint and validate all fields. | Four retries recovered all four invalid responses in the completed development run. The prompt and fallback were frozen before test inference. |
| The original benchmark could not distinguish ambiguity in the reference decisions from errors by a model. | Collect a separate blind assessment, exclude practice cases and compare both label sets on identical reviews. | The reference and manual labels agree exactly on 30 of 50 reviews. Preserve both sets. |
| The two point estimates suggested a lead for Qwen, but 50 reviews leave substantial uncertainty. | Bootstrap whole reviews in pairs so that theme combinations and model comparisons stay intact. | The 95% interval for the difference includes zero. |
| Refreshing the report could start inference or include outdated audit scores. | Add offline regeneration from complete cached predictions. Recompute the audit and check it against the saved summary and label lock before export. | The offline build reproduced 229 trend groups, 480 start-year windows and all original benchmark scores. |
| The original write-up left the source of the reference labels unclear. | Separate my experimental design and manual audit from the AI reference annotations and Qwen training targets. | The published scores, predictions and label locks are unchanged. |

## Measured development run

The filter retained 30,096 of 43,886,944 reviews. All 65 observed brand × device × rating strata occur in both reference splits. The 100 development, 200 test, 20,000 training and 100 extra review IDs are mutually disjoint.

Ollama 0.40.25 served Qwen3 4B (digest prefix `359d7dd4bcda`) on an RTX 4060 Laptop GPU. The final development run completed 100 reviews in 43.45 seconds, including retries. Micro F1 was 0.694, macro F1 was 0.673, and 49 theme sets matched exactly. These numbers describe development only.

## Frozen test benchmark

The final request fingerprint begins with `44617e82e1a3`. The run locked the sample, corpus, guide, reference and student configuration before test inference. The test set is reserved for evaluation and post hoc failure analysis.

| Run | Cases | Seconds | Input tokens | Output tokens | Retry cases | Clipped inputs |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 4B · test | 200 | 82.47 | 120,730 | 4,248 | 4 | 1 |

All 200 predictions passed validation. The model matched 77 entire theme sets. The [score table](docs/scores.csv) separates extra tags from misses. The benchmark measures agreement with the AI references. The subsequent audit leaves those decisions frozen.

## Blind human audit

I was the sole human reviewer. The scoring script excludes practice cases and checks that the remaining labels stay unchanged across runs. The labeling screen shows title, body and device type. It hides ratings, predictions and reference decisions. No test cases were used for prompt work or model selection.

The audit covers all five brands, all three device types and 25 of 65 observed brand × device × rating combinations. The one- through five-star counts were 9, 6, 7, 8 and 20. The fixed ordering uses the same seeded hash used to select within strata. The subset may differ substantially from the full test and the review population. It does not check the second agent’s test batch.

| Compared against one reviewer | Micro F1 | 95% interval | Macro F1 | Complete matches | Labels per review |
|---|---:|---:|---:|---:|---:|
| AI reference labels | 0.758 | 0.675–0.837 | 0.740 | 30/50 | 1.66 |
| Qwen3 4B | 0.604 | 0.503–0.698 | 0.551 | 20/50 | 1.78 |
| TF-IDF + logistic regression | 0.511 | 0.418–0.600 | 0.484 | 14/50 | 2.28 |

The reviewer assigned 1.40 labels per review. In the same 50 reviews, scoring against the original references gave Qwen 0.628 and the student 0.609 micro F1. Comparing those values with the table isolates the change in labels while holding the reviews and model outputs fixed. The manually scored subset is part of the 200 held-out cases.

Each of 10,000 paired bootstrap draws (seed 42) samples 50 reviews with replacement. All labels stay together within a review. Each draw recomputes micro F1 from pooled TP, FP and FN counts for each model, then subtracts the student score from Qwen’s. The central 95% interval for the observed gap of +0.0929 runs from −0.0001 to +0.1898. The sample leaves the ordering uncertain. The intervals capture variation in the sampled reviews and omit uncertainty between reviewers.

An independent scikit-learn check reproduced micro F1, macro F1 and exact match for each comparison. A review-level comparison found 20 differences between human and reference label sets. The `other` label differed in nine and `durability` in seven. Multiple themes can differ in a single case. No disagreements were used to revise the frozen scores.

### Durability in the same 50 reviews

| Compared with my seven durability tags | Flagged | Both flagged | Extra | Missed | Precision |
|---|---:|---:|---:|---:|---:|
| AI reference labels | 10 | 5 | 5 | 2 | 50.0% |
| Qwen3 4B | 14 | 4 | 10 | 3 | 28.6% |

The seven differences between the AI references and my labels are distinct from the 13 differences between Qwen and my labels. Applying the audit precision to all 30,096 reviews would assume this small, uneven subset represents the full corpus.

## Full local run

Qwen generated 20,000 training targets in 7,678 seconds. Training the student on 75,000 TF-IDF features took 8.33 seconds. The student processed the held-out batch in 0.339 seconds and matched 48 of 200 label sets exactly. It produced 48 false positives for value, its largest excess. Both models disagreed with at least one reference theme on the same 113 reviews.

Qwen qualified for the full pass under the fixed selection rule. Its development macro F1 was 0.673, compared with 0.632 for the student. The run reused matching predictions, resumed at 21,894 verified reviews after a pause and finished all 30,096. Recorded inference time totaled 11,580 seconds across the combined predictions, excluding the pause. There were 552 validation retries, 91 clipped inputs and no missing predictions.

The first release check stopped when the headset question spanned a year below the publication threshold. Adding the visible annual rows would have omitted part of the period. The exporter now computes full date ranges before applying the minimum. A regression test verifies that a small year contributes to a valid multi-year total and remains hidden on its own. The 229 trend groups and 480 start-year windows each contain at least 50 reviews. The headset query matches a separate join against the full review and prediction tables (326 reviews, 122 durability mentions).

## Reproduction notes

The local run used Python 3.14, DuckDB 2.0.1, Lingua 2.2.0, Pydantic 2.14.4 and scikit-learn 1.10.0 on Windows. The two measured models run locally. Gemini remains unmeasured because no key was configured. No API cost is inferred from Qwen token counts.

The software and connectivity hypothesis in the README comes from the following overlap check on the complete private prediction file. The 739 matches count reviews once, even if other themes also appear. Two issues in one review may be unrelated.

```sql
SELECT count(*) AS reviews_with_both
FROM read_json('runs/qwen_all.jsonl', format = 'newline_delimited',
               columns = {themes: 'VARCHAR[]'})
WHERE list_has_all(themes, ['software', 'connectivity']);
```

The sample seed is 42. Full review text, reference labels, detailed errors, model weights and local run metadata stay outside Git. The public report uses an allowlist of dimensions and numeric metrics. Scores from test fixtures never populate the published report.

Run `python -m pytest -q tests/test_public_results.py` to reconstruct the benchmark micro and macro F1 from the downloadable support and error counts. The same tests check the trend denominators, suppression threshold and agreement between the charts and CSV. These checks work directly on the published aggregates without access to the private labels.

# Experiment log

## Acceptance criteria

| Stage | Evidence needed |
|---|---|
| 1 · Data | Both official archives checked against disk space. Parquet products and reviews, counts through every filter, 100 dev and 200 held-out cases, zero split overlap. |
| 2 · Labels and taggers | Complete validated references under one guide. Invalid model JSON rejected. Scoring agrees with a separate scikit-learn calculation. |
| 3 · Experiments | Paired scores over exactly 200 held-out cases per model. Token accounting, throughput, estimated Gemini cost, private error rows and examples. |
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

## Measured development run

The filter retained 30,096 of 43,886,944 reviews. All 65 observed brand × device × rating strata occur in both reference splits. The 100 development, 200 test, 20,000 training and 100 extra review IDs are mutually disjoint.

Ollama 0.40.25 served Qwen3 4B (digest prefix `359d7dd4bcda`) on an RTX 4060 Laptop GPU. The final development run completed 100 reviews in 43.45 seconds, including retries. Micro F1 was 0.694, macro F1 was 0.673, and 49 theme sets matched exactly. These numbers describe development only.

## Frozen test benchmark

The final request fingerprint begins with `44617e82e1a3`. The run locked the sample, corpus, guide, reference and student configuration before test inference. The test set is reserved for evaluation and post hoc failure analysis.

| Run | Cases | Seconds | Input tokens | Output tokens | Retry cases | Clipped inputs |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 4B · test | 200 | 82.47 | 120,730 | 4,248 | 4 | 1 |

All 200 predictions passed validation. The model matched 77 entire theme sets. The [score table](docs/scores.csv) separates extra tags from misses. The benchmark measures agreement with one set of reference decisions. There has been no independent human adjudication.

## Full local run

Qwen generated 20,000 training targets in 7,678 seconds. Training the student on 75,000 TF-IDF features took 8.33 seconds. The student processed the held-out batch in 0.339 seconds and matched 48 of 200 label sets exactly. It produced 48 false positives for value, its largest excess. Both models disagreed with at least one reference theme on the same 113 reviews.

Qwen qualified for the full pass under the fixed selection rule. Its development macro F1 was 0.673, compared with 0.632 for the student. The run reused matching predictions, resumed at 21,894 verified reviews after a pause and finished all 30,096. Recorded inference time totaled 11,580 seconds across the combined predictions, excluding the pause. There were 552 validation retries, 91 clipped inputs and no missing predictions.

The first release check stopped when the headset question spanned a year below the publication threshold. Adding the visible annual rows would have omitted part of the period. The exporter now computes full date ranges before applying the minimum. A regression test verifies that a small year contributes to a valid multi-year total and remains hidden on its own. The 229 trend groups and 480 start-year windows each contain at least 50 reviews. The headset query matches a separate join against the full review and prediction tables (326 reviews, 122 durability mentions).

## Reproduction notes

The sample seed is 42. Full review text, reference labels, detailed errors, model weights and local run metadata stay outside Git. The public report uses an allowlist of dimensions and numeric metrics. Scores from test fixtures never populate the published report.

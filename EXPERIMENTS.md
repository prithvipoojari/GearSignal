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

## Reproduction notes

The sample seed is 42. Full review text, reference labels, detailed errors, model weights and local run metadata stay outside Git. The public report uses an allowlist of dimensions and numeric metrics. Scores from test fixtures never populate the published report.

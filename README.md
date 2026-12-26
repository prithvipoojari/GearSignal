# GearSignal

[Interactive report](https://prithvipoojari.github.io/GearSignal/) · [Human audit](#blind-human-audit) · [Who labeled the reviews?](#who-labeled-the-reviews) · [Labeling guide](LABELING.md) · [Experiment log](EXPERIMENTS.md) · [Tests](https://github.com/prithvipoojari/GearSignal/actions/workflows/tests.yml)

**When a team has more feedback than it can read, how reliably can a local LLM tag customer complaints, and what does a faster CPU classifier miss?**

I designed GearSignal’s development workflow and tests around 30,096 Amazon reviews of gaming keyboards, mice and headsets. I compared Qwen3 4B with a CPU classifier trained on 20,000 of Qwen’s predictions, then independently labeled 50 held-out reviews without seeing either model’s answers.

| What I measured | Qwen3 4B · GPU | TF-IDF + logistic regression · CPU |
|---|---:|---:|
| **Micro F1 against my blind labels** · 50 reviews | **0.604** | **0.511** |
| Micro F1 against AI reference labels · same 50 | 0.628 | 0.609 |
| Micro F1 against AI reference labels · all 200 | 0.672 | 0.631 |
| Inference throughput · 200-review batch | 145.5 reviews/min | 35,432.2 reviews/min |

The CPU classifier processed **243.5× as many reviews per minute** on that batch, excluding training and label generation. Qwen agreed more closely with my labels, but the 95% interval for the difference included zero. I’d test the CPU model for sorting a review queue and have people check which complaints it misses.

## Who labeled the reviews?

I designed the split and evaluation protocol. I reserved 100 reviews for development and 200 for held-out testing, stratified by brand, device type and star rating. The [labeling guide](LABELING.md) defines 12 labels and allows multiple complaints per review.

- **Development and test references.** Three AI agents applied the guide to each review’s title, text and device type without seeing the evaluated models’ predictions. One labeled the 100 development reviews. Two others each labeled a different half of the 200-review test set. Each review received one reference annotation. The combined test labels were frozen before Qwen ran on the test set.
- **Training labels.** Qwen tagged a separate pool of 20,000 reviews to train the CPU classifier, called the student. Neither development nor test reviews entered training.
- **Human audit.** I practiced on the first 10 test reviews with feedback, then labeled reviews 11–60 blind to the AI references, model predictions and ratings. Only those 50 count toward the audit. They are part of the 200 held-out reviews.

The full benchmark measures agreement with AI annotations. The audit checks how the same predictions compare with one human reader. [See how the reference files were verified.](EXPERIMENTS.md#label-provenance)

## Blind human audit

**Durability illustrates why the audit matters.** Qwen flagged 14 of the 50 reviews for durability. I flagged seven. Only four of Qwen’s 14 flags matched mine (28.6% precision), and it missed three of my seven. I’d inspect the flagged cases before using the trend chart to recommend a hardware change.

Holding the 50 reviews and predictions fixed, switching from AI references to my labels lowered micro F1 by 0.024 for Qwen and 0.098 for the student. The AI references and my labels matched exactly on 30 of 50 reviews (micro F1 0.758). The largest disagreement counts involved `other` (9) and `durability` (7). A single review can contribute to both.

The 95% bootstrap intervals against my labels were **0.503–0.698** for Qwen and **0.418–0.600** for the student. The paired gap was **+0.0929** with a 95% interval of **−0.0001 to +0.1898**. Each of 10,000 resamples drew whole reviews and used the same draw for both models.

All 50 reviews came from the first of the two test batches. They cover 25 of 65 brand × device × rating combinations, and 20 had five stars. The intervals describe variability within that subset and cannot account for reviewer bias or missing combinations. The audit left the prompt, training data, model selection and original benchmark unchanged. [Explore the audit](https://prithvipoojari.github.io/GearSignal/#audit) or [read the experiment details](EXPERIMENTS.md#blind-human-audit).

[![GearSignal report comparing model throughput and agreement with human and AI reference labels](assets/report.png)](https://prithvipoojari.github.io/GearSignal/)

## Held-out benchmark

| Model vs. 200 AI references | Micro F1 | Macro F1 | Exact match | Batch time |
|---|---:|---:|---:|---:|
| Qwen3 4B · RTX 4060 Laptop | 0.672 | 0.660 | 38.5% | 82.47 s |
| TF-IDF + logistic regression · CPU | 0.631 | 0.629 | 24.0% | 0.339 s |

The CPU time includes loading the fitted classifier. Producing the 20,000 training labels took Qwen about 2 hours 8 minutes, and fitting the student took 8.33 seconds. The throughput ratio describes inference on one batch. It cannot establish dollar savings.

Qwen’s highest F1 against the AI references was for sensor and click complaints (0.880, 25 reference positives). It missed 40 of 48 complaints tagged `other` (F1 0.250). The [per-theme table](docs/scores.csv) includes precision, recall, F1, support, false positives and false negatives. The optional Gemini runner has no measured results or cost estimate in this release.

## Gaming peripherals as a case study

DuckDB scanned **43,886,944 Electronics reviews**. The filtered set covers 287 products across five brands and three device types. In [the report](https://prithvipoojari.github.io/GearSignal/#trends), select a brand and device to compare complaint shares over time.

Qwen met the processing budget and led on development macro F1 (0.673 vs 0.632), so it tagged the full corpus. It found at least one complaint in **17,368 of 30,096 reviews (57.7%)**. Durability led with 8,205 mentions (27.3%), followed by connectivity (20.4%) and comfort (17.0%).

Among 326 headset reviews from January 2021 through September 2023, durability also led (122 reviews, 37.4%). Sound or microphone issues followed (99, 30.4%), then connectivity (76, 23.3%). These are model estimates and themes overlap.

### What a hardware team could test

| Decision | Evidence | Proposed next check |
|---|---|---|
| Where to investigate wear | Qwen flagged durability in 37.4% of headset reviews from 2021 through September 2023. My audit found several disputed durability tags across devices. | Read a sample by model and time to failure. Separate defects on arrival from wear before comparing with warranty data. |
| Which connection problems to reproduce | 739 reviews in the full corpus mentioned both connectivity and software according to Qwen. | Check whether those reviews describe the same incident. Reproduce pairing, wake and profile changes across firmware versions. |
| Where to try CPU triage | The student matched 33 of 35 sound or mic tags in the AI test references and added 10 extra. | Pilot a queue of suggested cases for human review. Sample unflagged reviews too, and track missed complaints and review time. |

## How I built this

I chose gaming keyboards, mice and headsets because a positive review can still describe a broken scroll wheel or a dropped connection. I designed the tests to measure how well each model identifies specific complaints and how quickly it processes the same reviews.

![DuckDB filters Electronics reviews into Parquet. The student trains on Qwen labels. AI agents supplied development and test references, and a human audited 50 test reviews.](assets/architecture.svg)

The implementation uses Python, DuckDB, Parquet, Pydantic and scikit-learn. The project separates source reviews, reference labels, model output and public aggregates. The [log](EXPERIMENTS.md) records what changed and why. The fixed [guide](LABELING.md) gives the rules for the 12 labels.

### Data pipeline

The metadata pass matched 287 parent products from 1,610,012 listings. Thirteen of fifteen possible brand and device combinations are represented. No qualifying HyperX mice or keyboards appeared under these rules.

| Review filter | Rows kept |
|---|---:|
| Original Electronics category | 43,886,944 |
| Product join | 35,242 |
| Valid fields | 35,242 |
| Minimum length | 31,095 |
| Unique normalized body | 30,735 |
| Classified as English | 30,096 |

1. The [McAuley Lab dataset site](https://amazon-reviews-2023.github.io/) links directly to [Electronics metadata](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Electronics.jsonl.gz) and [reviews](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Electronics.jsonl.gz). The downloader checks both sizes and free space first. It reserves 8 GiB for intermediates and supports resuming interrupted transfers.
2. Normalize brand from the top-level brand, metadata details and store, in that order. Match Corsair, Logitech, Razer, SteelSeries and HyperX. Require a gaming cue in title or category, prefer an unambiguous title, and exclude accessories and mixed product types. Keep one product per parent ASIN.
3. DuckDB projects only the required gzip JSON fields, joins on `parent_asin`, and spills intermediates to disk. The raw archive contains reviewer identifiers. No reviewer identifier is selected for the derived tables, transmitted as a model field or published.
4. Keep non-null bodies with valid ratings and timestamps, normalize markup and spaces, require 40 characters and eight words, and retain the earliest instance of each case-insensitive body across products. A content hash identifies reviews locally. Lingua classifies the first 350 characters in low-accuracy mode. Only English classifications survive.
5. Save products and reviews as Parquet. Record the funnel in `data/counts.json`. Draw one review per observed brand × product type × star rating stratum per round, with deterministic seeded tie-breaking. Reserve 100 development cases, then 200 test cases. Use separate random pools for up to 20,000 student training cases and another 100 Gemini cases.

### Experiment protocol

- **Labeling rules** allow multiple complaint themes. The `no_complaint` label must stand alone. The same guide applies to the AI references and my blind review.
- **Qwen3 4B** runs via Ollama with thinking disabled, temperature zero, an 8,192-token context and a 128-token output cap. **Gemini 3.5 Flash-Lite** runs via the REST API on the test and extra splits only. The models receive the same initial instructions. Long inputs preserve both ends. Pydantic rejects empty arrays, duplicates, unknown themes and conflicting labels. If Qwen returns an invalid label list, a single retry requests a Boolean for each complaint. All false maps to `no_complaint`. A second failure stops the run.
- **The student** fits L2-normalized unigram and bigram TF-IDF on the training pool only, with a 75,000-feature ceiling and a minimum document frequency of two. Eleven class-balanced binary logistic regressions use a fixed probability cutoff above 0.5. An empty set becomes `no_complaint`. A constant predictor handles any class missing positive or negative examples.
- **Holdout controls** verify split hashes and disjointness. The first training or test run locks the prompt, guide, student code and split fingerprints. Only development results inform prompt work and trend selection. The scoring code requires an exact ID match and freezes the test references on first scoring.
- **Metrics** report precision, recall, F1 and support by label. Micro F1 pools all TP, FP and FN. Macro F1 averages all 12 label scores equally. Undefined metrics are zero. Private error files record missed and extra labels per review. The public report includes only aggregate counts.
- **Performance** uses completed reviews per minute. LLM timing includes pacing, inference, retries and validation. Student timing includes model loading and I/O. Local estimates exclude power and hardware. Gemini cost per 10,000 uses actual input, cache and output counts, including thinking tokens. The [standard USD price table](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) was checked December 23, 2026. Rates per million tokens are $0.30 uncached input, $0.03 cached input and $2.50 output. Unmetered failures are logged separately.
- **Trend selection** caps Gemini usage and gives the local full pass an eight-hour budget. Prefer the student unless Qwen fits the budget and beats it by more than 0.02 development macro F1. Each theme's share divides the number mentioning that complaint by **all** reviews in the group. Multiple themes can overlap. Groups below 50 reviews are suppressed.

## Run on Windows

### Try the published analysis

Open `docs/index.html` directly for the interactive charts. To run the tests and query the published aggregates, use PowerShell in the project root. Neither command needs an API key or the source dataset.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q -W error
gearsignal ask "What do headset buyers complain about most since 2021?"
```

The query should return 326 reviews and 122 durability mentions. It binds filters to a read-only DuckDB query over the aggregate files. It accepts one optional brand, device type and year or start year. When an annual group is hidden, it uses a [complete date range](docs/since.csv) calculated before applying the 50-review minimum.

### Rebuild from source

Use a separate checkout for a new study. Preparation replaces the local aggregate report. Reviews, reference decisions, model weights and run records stay private, so a fresh study needs its own labels and will produce different scores. The [experiment log](EXPERIMENTS.md) records the release environment and inputs.

```powershell
gearsignal download --check
gearsignal download
gearsignal prepare
```

The preparation command writes `data/splits/{dev,test,train,extra}.jsonl`, a hash manifest and `strata.csv`. Existing samples are protected. The commands below let a human create new references for a separate run. The published benchmark used the AI annotations [described above](#who-labeled-the-reviews). The annotation tool saves only local review hashes and themes.

```powershell
python -m gearsignal.annotate data/splits/dev.jsonl data/reference/dev.jsonl
python -m gearsignal.annotate data/splits/test.jsonl data/reference/test.jsonl
```

Start [Ollama for Windows](https://docs.ollama.com/windows) locally. With the portable Windows build under `.tools/ollama` and existing weights under `.tools/models`, run `.\scripts\Start-LocalModel.ps1` after a restart. Otherwise, use the first command below to download the model if needed. The final command resumes matching predictions, trains the student, scores both models, selects a local tagger and regenerates the report.

```powershell
ollama pull qwen3:4b
gearsignal tag qwen dev
gearsignal score dev
gearsignal local
```

### Run an independent audit

Have a reviewer who has not seen the references or predictions label a fixed number of test reviews in order. The tool saves each answer. Enter `q` to stop. If the reviewer receives feedback during practice, record those leading review IDs in `data/manual/calibration.json` under `review_ids` before scoring. For this release, the first 10 of 60 were practice. Skip the calibration file if there was no practice.

```powershell
python -m gearsignal.annotate data/splits/test.jsonl data/manual/test.jsonl
gearsignal audit
gearsignal report --trends --offline
```

Scoring freezes the blind labels in order. Preserve the originals and keep any later adjudication separate. The offline report uses completed local predictions and verifies the audit before exporting aggregate scores. Only load trusted, locally trained models.

### Optional Gemini comparison

Set `GEMINI_API_KEY` in the current process through a local secret manager. These commands send review titles, text and device types to Google and can incur API charges. The default pace is 12 requests per minute. The 200 test reviews determine F1. The 100 extra reviews are for usage and timing only. If an audit already exists, rerun `gearsignal audit` after adding a model and before rebuilding the report.

```powershell
gearsignal tag gemini test
gearsignal tag gemini extra
if (Test-Path runs/human_test.json) { gearsignal audit }
gearsignal report --trends --offline
```

## Failure analysis and limitations

These paraphrased cases show disagreements with the AI test references. A disagreement can reflect a model error or an ambiguous reference decision.

- **Praise mistaken for a complaint.** A headset owner liked the fit but reported failure after a year. Qwen added comfort to the correct durability tag. It produced 24 extra comfort tags overall.
- **Defect mistaken for wear.** A buyer objected to paying a premium for a keyboard with a dead key on arrival. Qwen identified the key failure, missed the price objection and added durability despite no history of wear.
- **Overly specific diagnosis.** A buyer reported a mouse dying after three months. The student added a sensor or button problem without evidence. Qwen correctly limited the label to durability.

Some apparent errors are ambiguous. A buyer described disabling automatic power-off and praised the audio. The reference treated the setup friction as a software complaint while Qwen found no criticism. Resolving disputed cases would require another reviewer and a separate adjudication pass. These cases stay out of prompt tuning.

Amazon reviewers aren't all gamers. Review counts describe reported experiences and cannot establish device failure rates or market share. The category excludes some gaming products sold elsewhere. Brand and type inference can miss model-only titles or retain ambiguous bundles. Short reviews, duplicate text, language detection and the partial final year can shift the mix. A balanced test sample differs from the corpus distribution, and rare labels have uncertain estimates. The student can reproduce teacher errors.

## Source and citation

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, UC San Diego. The archive ends in September 2023. The report uses historical Amazon reviews and has no affiliation with any device manufacturer.

Yupeng Hou, Jiacheng Li, Zhankui He, An Yan, Xiusi Chen and Julian McAuley (2024). [Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952). arXiv:2403.03952.

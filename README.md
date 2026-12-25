# GearSignal

[Interactive report](https://prithvipoojari.github.io/GearSignal/) · [Labeling guide](LABELING.md) · [Experiment log](EXPERIMENTS.md) · [Tests](https://github.com/prithvipoojari/GearSignal/actions/workflows/tests.yml)

A gamer can love a mouse and still have to replace it after the wheel breaks. A star rating loses that distinction. I designed GearSignal to find the specific complaints in reviews and to test whether a small CPU classifier can learn them from a local language model.

## Results

The pipeline scanned **43,886,944 Electronics reviews** and retained **30,096**. The metadata pass matched 287 parent products from 1,610,012 listings. Thirteen of fifteen possible brand and device combinations are represented. No qualifying HyperX mice or keyboards appeared under these rules. Missing combinations mean missing evidence.

| Review filter | Rows kept |
|---|---:|
| Original Electronics category | 43,886,944 |
| Product join | 35,242 |
| Valid fields | 35,242 |
| Minimum length | 31,095 |
| Unique normalized body | 30,735 |
| Classified as English | 30,096 |

### Held-out benchmark

| Model | Test reviews | Micro F1 | Macro F1 | Exact match | Reviews/min |
|---|---:|---:|---:|---:|---:|
| Qwen3 4B · RTX 4060 Laptop | 200 | 0.672 | 0.660 | 38.5% | 145.5 |
| TF-IDF + logistic regression · CPU | 200 | 0.631 | 0.629 | 24.0% | 35,432.2 |

The student learned from 20,000 Qwen-labeled reviews. It processed this test batch about **243 times faster** than Qwen, with a 0.041 drop in micro F1. This comparison excludes training and the upfront cost of generating those labels.

Qwen identified sensor and click complaints most reliably (F1 0.880, 25 reference positives). It missed 40 of 48 complaints tagged `other` (F1 0.250). The [per-theme table](docs/scores.csv) includes precision, recall, F1, support, false positives and false negatives.

Only completed runs appear above. Full-set charts require one valid prediction per filtered review. The additional Gemini sample is excluded from test F1. Gemini usage and dollar costs are pending a metered run.

### What buyers complained about

Qwen met the processing budget and led on development macro F1 (0.673 vs 0.632), so it tagged the full corpus. It found at least one complaint in **17,368 of 30,096 reviews (57.7%)**. Durability led with 8,205 mentions (27.3%), followed by connectivity (20.4%) and comfort (17.0%).

Among 326 headset reviews from January 2021 through September 2023, durability also led (122 reviews, 37.4%). Sound or microphone issues followed (99, 30.4%), then connectivity (76, 23.3%). These are model estimates and themes overlap.

## How I built this

I chose gaming keyboards, mice and headsets because I wanted the labels to distinguish, for example, switch chatter from tracking problems. I chose three approaches with different operating costs. Qwen supplies local predictions and training targets. Gemini provides a capped external comparison. A TF-IDF student tests how much of the teacher's behavior a laptop CPU can reproduce.

The implementation uses Python, DuckDB, Parquet, Pydantic and scikit-learn. The project separates source reviews, reference labels, model output and public aggregates. The [log](EXPERIMENTS.md) records what changed and why. The fixed [guide](LABELING.md) gives the rules for the 12 labels.

### Data pipeline

1. The [McAuley Lab dataset site](https://amazon-reviews-2023.github.io/) links directly to [Electronics metadata](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Electronics.jsonl.gz) and [reviews](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Electronics.jsonl.gz). The downloader checks both sizes and free space first. It reserves 8 GiB for intermediates and supports resuming interrupted transfers.
2. Normalize brand from the top-level brand, metadata details and store, in that order. Match Corsair, Logitech, Razer, SteelSeries and HyperX. Require a gaming cue in title or category, prefer an unambiguous title, and exclude accessories and mixed product types. Keep one product per parent ASIN.
3. DuckDB projects only the required gzip JSON fields, joins on `parent_asin`, and spills intermediates to disk. The raw archive contains reviewer identifiers. No reviewer identifier is selected for the derived tables, transmitted as a model field or published.
4. Keep non-null bodies with valid ratings and timestamps, normalize markup and spaces, require 40 characters and eight words, and retain the earliest instance of each case-insensitive body across products. A content hash identifies reviews locally. Lingua classifies the first 350 characters in low-accuracy mode. Only English classifications survive.
5. Save products and reviews as Parquet. Record the funnel in `data/counts.json`. Draw one review per observed brand × product type × star rating stratum per round, with deterministic seeded tie-breaking. Reserve 100 development cases, then 200 test cases. Use separate random pools for up to 20,000 student training cases and another 100 Gemini cases.

### Experiment protocol

- **Reference labels** use the title, body and device type. A review can have multiple themes. `no_complaint` is exclusive. The references lack independent human validation. The evaluation measures agreement with those references.
- **Qwen3 4B** runs via Ollama with thinking disabled, temperature zero, an 8,192-token context and a 128-token output cap. **Gemini 3.5 Flash-Lite** runs via the REST API on the test and extra splits only. The models receive the same initial instructions. Long inputs preserve both ends. Pydantic rejects empty arrays, duplicates, unknown themes and conflicting labels. If Qwen returns an invalid label list, a single retry requests a Boolean for each complaint. All false maps to `no_complaint`. A second failure stops the run.
- **The student** fits L2-normalized unigram and bigram TF-IDF on the training pool only, with a 75,000-feature ceiling and a minimum document frequency of two. Eleven class-balanced binary logistic regressions use a fixed probability cutoff above 0.5. An empty set becomes `no_complaint`. A constant predictor handles any class missing positive or negative examples.
- **Holdout controls** verify split hashes and disjointness. The first training or test run locks the prompt, guide, student code and split fingerprints. Only development results inform prompt work and trend selection. The scoring code requires an exact ID match and freezes the test references on first scoring.
- **Metrics** report precision, recall, F1 and support by label. Micro F1 pools all TP, FP and FN. Macro F1 averages all 12 label scores equally. Undefined metrics are zero. Private error files record missed and extra labels per review. The public report includes only aggregate counts.
- **Performance** uses completed reviews per minute. LLM timing includes pacing, inference, retries and validation. Student timing includes model loading and I/O. Local estimates exclude power and hardware. Gemini cost per 10,000 uses actual input, cache and output counts, including thinking tokens. The [standard USD price table](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) was checked December 23, 2026. Rates per million tokens are $0.30 uncached input, $0.03 cached input and $2.50 output. Unmetered failures are logged separately.
- **Trend selection** caps Gemini usage and gives the local full pass an eight-hour budget. Prefer the student unless Qwen fits the budget and beats it by more than 0.02 development macro F1. Each theme's share divides the number mentioning that complaint by **all** reviews in the group. Multiple themes can overlap. Groups below 50 reviews are suppressed.

## Run on Windows

Use PowerShell in the project root. Tests use synthetic reviews and mock provider responses. They need neither an API key nor the dataset.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q -W error
gearsignal download --check
gearsignal download
gearsignal prepare
```

The preparation command writes `data/splits/{dev,test,train,extra}.jsonl`, a hash manifest and `strata.csv`. Existing samples are protected. Follow the guide for an independent blind pass. The output files contain local hashes and themes only.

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

For the capped external comparison, set `GEMINI_API_KEY` in the current process through a local secret manager. These commands send review titles, text and device types to Google and can incur API charges. The default pace is 12 requests per minute. A rerun reuses validated predictions and retries a failed row.

```powershell
gearsignal tag gemini test
gearsignal tag gemini extra
gearsignal report --trends
gearsignal ask "What do headset buyers complain about most since 2021?"
```

The last command supports top-complaint questions with one optional brand, device type and year or start year. It binds filters to a read-only DuckDB query over the published aggregates. When an annual group is hidden, the query uses a [complete date range](docs/since.csv) calculated before applying the 50-review minimum. It declines requests without enough data. Open `docs/index.html` offline or visit Pages. Private diagnostics stay in `runs/`. Load only trusted, locally trained model files.

## Failure analysis and limitations

These held-out errors illustrate why theme-level counts matter. Examples are paraphrased.

- **Praise mistaken for a complaint.** A headset owner liked the fit but reported failure after a year. Qwen added comfort to the correct durability tag. It produced 24 extra comfort tags overall.
- **Defect mistaken for wear.** A buyer objected to paying a premium for a keyboard with a dead key on arrival. Qwen identified the key failure, missed the price objection and added durability despite no history of wear.
- **Overly specific diagnosis.** A buyer reported a mouse dying after three months. The student added a sensor or button problem without evidence. Qwen correctly limited the label to durability.

Some apparent errors are ambiguous. A buyer described disabling automatic power-off and praised the audio. The reference treated the setup friction as a software complaint while Qwen found no criticism. An independent review of disagreements would help separate labeling noise from model errors. These cases stay out of prompt tuning.

Amazon reviewers aren't all gamers. Review counts measure reported experiences, not device failure rates or market share. The category excludes some gaming products sold elsewhere. Brand and type inference can miss model-only titles or retain ambiguous bundles. Short reviews, duplicate text, language detection and the partial final year can shift the mix. A balanced test sample differs from the corpus distribution, and rare labels have uncertain estimates. The student can reproduce teacher errors.

## Source and citation

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, UC San Diego. The archive ends in September 2023. The report uses historical Amazon reviews and has no affiliation with any device manufacturer.

Yupeng Hou, Jiacheng Li, Zhankui He, An Yan, Xiusi Chen and Julian McAuley (2024). [Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952). arXiv:2403.03952.

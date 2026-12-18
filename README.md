# Stock-ticket-sentiments

Ticker Sentiment Analyzer — scrape a stock's news headlines from finviz, run
Hugging Face sentiment models locally, and produce a per-ticker sentiment
report. All-local pipeline: web scraping → parsing → HF inference →
aggregation → visualization.

## Results

See [FINDINGS.md](FINDINGS.md) for the first real end-to-end run (SLGL,
2026-12-18: 12 headlines, both pinned models, 16.7% agreement). Real report
output is committed under `examples/`:

![SLGL sentiment breakdown, 2026-12-18](examples/SLGL_2026-12-18_breakdown.png)

## Pipeline stages

| Stage | File | Job |
| --- | --- | --- |
| Part 1 | `scrape.py` | finviz news list + article content → `data/sentiment.db` (SQLite) |
| Part 2 | `clean.py` | clean & normalize stored content |
| Part 3 | `sentiment.py` | score headlines/content with a HF sentiment model |
| Part 4 | `report.py` | per-ticker charts + text summary |
| Part 5 | `compare_models.py` | pairwise disagreement + three-model labelled evaluation |
| Part 6 | `analyze.py` | CLI entry point running the stages in order |

## Part 1 usage

```bash
pip install -r requirements.txt
python scrape.py ingest SLGL            # finviz news list -> SQLite (6h per-ticker cooldown)
python scrape.py ingest SLGL --force    # bypass cooldown
python scrape.py content --limit 20     # fetch pending article content
python scrape.py run SLGL               # ingest + content pass
python scrape.py watchlist              # ingest + content over the default watchlist
python scrape.py status                 # DB summary
```

Raw scrapes are cached in `data/sentiment.db`; analysis stages read the DB
and never re-scrape. Politeness: a random delay in [1s, 50s]
(`POLITE_SLEEP_MIN_S`/`POLITE_SLEEP_MAX_S`) between ticker fetches and between
per-domain article fetches, plus the 6h per-ticker cooldown.

## Part 2 usage

```bash
python clean.py                          # rebuild clean_articles from articles (idempotent)
TEXT_SOURCE=content_first python clean.py  # score full content instead of headlines (default: headline)
```

`clean.py` prints rows in, rows out, and counts per filter reason
(`too_short`, `duplicate`). `published_at` is stored as ISO UTC
(finviz times are America/New_York).

## Part 3 usage

```bash
pip install -r requirements.txt          # first time: pulls torch + transformers
python sentiment.py                      # score unscored rows with cardiffnlp (primary)
python sentiment.py --model finbert     # financial-domain sentiment
python sentiment.py --model distilbert  # general SST-2 baseline (no neutral class)
python sentiment.py --ticker SLGL --limit 50
python sentiment.py --all                # cardiffnlp + finbert + distilbert
```

Scores land in `sentiment_scores` (`UNIQUE(clean_id, model)`, so re-runs never
double-score). Model weights cache under `data/hf` (`HF_HOME`); revisions are
pinned per model and stored in each row as `name@revision`. Long texts are
truncated at 512 tokens (Part 2 contract).

## Part 4 usage

```bash
python report.py --ticker SLGL                # reports/SLGL_<date>.md + 3 PNG charts
python report.py --watchlist                  # one report per watchlist ticker
```

Read-only against the scoring tables. Numeric score for charts: positive = +1,
neutral = 0, negative = -1 (reused by Part 5). Charts need matplotlib
(Agg backend, headless); without it the markdown report is still written.

## Part 5 usage

```bash
python sentiment.py --all                  # score all three models first
python compare_models.py                   # pairwise cardiffnlp/distilbert disagreement report
python compare_models.py --sample 20 --ticker SLGL
python compare_models.py --labels my_labels.csv  # three-model human-labelled evaluation
```

The default report is read-only against `sentiment_scores`: agreement rate,
strong-disagreement rate, 3x2 confusion matrix (distilbert has no neutral),
per-model stats, and the disagreement table sorted by |delta| then confidence
gap. `--sample` uses a fixed seed so runs are comparable.

For a controlled experiment, copy `examples/human_labels_template.csv` and add
one human label per row. `clean_id` references `clean_articles.id`; `label` must
be `negative`, `neutral`, or `positive`:

```csv
clean_id,label
1,positive
2,neutral
3,negative
```

`--labels` evaluates CardiffNLP (general social media), FinBERT (financial
domain), and DistilBERT (general-purpose SST-2 baseline) on the identical
complete rows. It reports coverage, accuracy, macro F1, per-class precision /
recall / F1, and a 3x3 confusion matrix per model. Missing scores and unknown
IDs are reported; scores from a different `TEXT_SOURCE` are excluded so every
model sees the same text. The evaluation writes
`reports/model_evaluation_<date>.md` and does not run inference itself.

## Part 6 usage

```bash
python analyze.py SLGL                  # full chain: ingest -> content -> clean -> score -> report
python analyze.py SLGL --force --limit 20 --model cardiffnlp
python analyze.py SLGL --stages clean,score   # subset of stages
python analyze.py --watchlist           # full chain over the default watchlist
python analyze.py status                # DB health check (counts by status/model)
```

Thin orchestrator: runs the stage modules in fixed order, prints a banner per
stage, and fails fast (earlier stages keep their committed work). Every stage
is idempotent, so re-running only fills gaps.

## Dashboard

The product dashboard pairs a Next.js + TypeScript frontend (`web/`) with a
read-only FastAPI backend (`dashboard/api.py`). It shows real portfolio metrics,
company sentiment trends, side-by-side model predictions, confidence-backed
explanation context, and human-labelled evaluation performance. See
`dashboard/README.md` for the full API and setup guide.

```bash
uv run python -m dashboard.api --db data/sentiment.db --labels my_labels.csv
cd web && npm ci && npm run dev    # http://127.0.0.1:3000
```

Both servers bind to loopback only. The original Gradio debugging inspector
remains available with `uv run python -m dashboard` at `127.0.0.1:7860`.

## Hire triggers (Phase 3, named)

The pipeline names its own scale-up signals; when either fires it prints
`HIRE TRIGGER hit: ...` to stdout:

| Trigger | Constant | Where |
| --- | --- | --- |
| Watchlist beyond 10 tickers per session | `scrape.HIRE_TRIGGER_MAX_SESSION_TICKERS = 10` | `scrape.py`, `report.py --watchlist`, `analyze.py --watchlist` |
| CPU time per report becoming the bottleneck | `report.HIRE_TRIGGER_REPORT_CPU_BUDGET_S = 60.0` | `report.py` per ticker |

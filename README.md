# Stock-ticket-sentiments

**Ticker Sentiment Analyzer** — an entry-level, fully local ML pipeline: scrape a
stock's news feed from [finviz](https://finviz.com), clean it, score every headline
with a Hugging Face sentiment model running on a normal CPU, and produce a
per-ticker report with charts. No Colab, no cloud, no API keys — everything runs
on a laptop and is cached in a local SQLite DB.

```
ticker ──► finviz news ──► SQLite ──► clean & normalize ──► HF sentiment (CPU)
                                                              │
        reports/{TICKER}.md + PNGs ◄── model comparison ◄─────┘
```

## Skills this project demonstrates

| Skill | Where |
| --- | --- |
| Web scraping & HTML parsing, polite rate limiting (UA, sleeps, per-ticker cooldown, backoff/retry) | `scrape.py`, `finviz.py` |
| Data storage & idempotent pipeline design (SQLite WAL, foreign keys, dedupe via URL-normalization + sha256/simhash) | `db.py`, `scrape.py`, `clean.py` |
| Text cleaning & normalization (HTML unescape, unicode NFKC, boilerplate stripping, ET→UTC timezone handling) | `clean.py`, `util.py` |
| Local NLP inference with Hugging Face `transformers` on CPU (pipelines, batching, 512-token truncation, pinned model revisions, label mapping to a canonical 3-class set) | `sentiment.py` |
| Reporting & visualization (matplotlib Agg headless charts, markdown reports) | `report.py` |
| Model evaluation & comparison (agreement rate, confusion matrix, disagreement analysis, seeded sampling) | `compare_models.py` |
| CLI design & orchestration (per-stage argparse CLIs, fail-fast pipeline runner, `status` health check) | `analyze.py` |
| Testing (stdlib `unittest`, injected fakes/mocks for network and models, temp-DB fixtures) | `tests/` |

## Pipeline stages

| Stage | File | Job |
| --- | --- | --- |
| Part 1 | `scrape.py` | finviz news list + article content → `data/sentiment.db` (SQLite) |
| Part 2 | `clean.py` | clean & normalize stored content → `clean_articles` |
| Part 3 | `sentiment.py` | score `clean_articles.text` with a local HF model → `sentiment_scores` |
| Part 4 | `report.py` | per-ticker markdown report + charts |
| Part 5 | `compare_models.py` | two-model disagreement table + confusion matrix |
| Part 6 | `analyze.py` | one-command CLI running all stages in order |

Every stage is **idempotent** — re-running only fills gaps and never double-scores
or re-scrapes. Analysis stages (Parts 2–5) are read-only against the DB and never
re-scrape.

## Quickstart

```bash
pip install -r requirements.txt        # beautifulsoup4; torch+transformers+matplotlib for scoring/charts
python analyze.py SLGL                 # full chain: ingest → content → clean → score → report
python analyze.py status               # DB health check
```

First scoring run downloads the model weights once (~500 MB for roberta) into
`data/hf` (`HF_HOME`); after that everything runs offline on CPU.

## Usage per stage

```bash
# Part 1 — fetching
python scrape.py ingest SLGL            # finviz news list -> SQLite (6h per-ticker cooldown)
python scrape.py ingest SLGL --force    # bypass cooldown
python scrape.py content --limit 20     # fetch pending article content
python scrape.py run SLGL               # ingest + content pass
python scrape.py watchlist              # ingest + content over the default watchlist

# Part 2 — cleaning
python clean.py                          # rebuild clean_articles from articles (idempotent)
TEXT_SOURCE=content_first python clean.py  # score full content instead of headlines (default: headline)

# Part 3 — sentiment scoring
python sentiment.py                      # score unscored rows with cardiffnlp (primary)
python sentiment.py --model distilbert  # secondary model (no neutral class)
python sentiment.py --ticker SLGL --limit 50
python sentiment.py --all                # every model in MODEL_CHOICES

# Part 4 — report
python report.py --ticker SLGL           # reports/SLGL_<date>.md + 3 PNG charts
python report.py --watchlist

# Part 5 — model comparison
python compare_models.py                 # reports/model_comparison_<date>.md + confusion PNG
python compare_models.py --sample 20 --ticker SLGL

# Part 6 — orchestrator
python analyze.py SLGL --stages clean,score   # subset of stages
python analyze.py --watchlist           # full chain over the default watchlist
```

## Data model (`data/sentiment.db`)

| Table | Contents |
| --- | --- |
| `articles` | raw finviz rows: url/url_norm (unique), headline, source, ET date+time, content + status (`pending`/`success`/`bad`/`blocked`), retry state |
| `clean_articles` | one row per article: cleaned headline/content, `text` scoring input, sha256 `text_hash`, `published_at` as ISO UTC |
| `sentiment_scores` | `UNIQUE(clean_id, model)`; label ∈ {negative, neutral, positive}, confidence, model as `name@pinned-revision` |
| `fundamentals`, `scrape_runs`, `bad_content` | finviz fundamentals, per-ticker fetch guard, rejected-content log |

Config flags: `TEXT_SOURCE=headline|content_first` (what gets scored) and
`--model cardiffnlp|distilbert` (primary 3-class roberta vs fast 2-class distilbert).
Numeric score used in charts/comparison: positive = +1, neutral = 0, negative = −1.

## Testing

```bash
python -m unittest discover -s tests -v
```

75 tests, stdlib-only: network and HF models are injected fakes, DBs are temp
fixtures. (CI workflow is tracked as an open issue.)

## Known limitations & bias note

- Long articles are scored on their first 512 tokens (v1; chunking is a possible extension).
- finviz per-ticker news skews toward press releases / promotional coverage (especially
  small biotechs like SLGL), so sentiment leans positive — stated in every report, not hidden.
- distilbert-sst-2 has no neutral class; the Part 5 confusion matrix is 3×2 by design.
- distilbert was trained on movie reviews and misreads some finance phrasing — that is
  exactly what the Part 5 disagreement table is for.

# dashboard/ — read-only Gradio UI over the sentiment DB

Run from the repo root:

```bash
uv pip install -r requirements.txt   # includes gradio
uv run python -m dashboard            # http://127.0.0.1:7860
uv run python -m dashboard --db data/sentiment.db --reports reports/ --port 7860
```

Guarantees: the DB is opened with `mode=ro` (the UI cannot mutate data), and
the server binds `127.0.0.1` only (`share=False`) — localhost, never public.

## Data layers (views)

| Tab | Source | Shows |
| --- | --- | --- |
| Health | `articles` by status + `scrape_runs` | per-ticker pending/success/bad/blocked, last finviz fetch |
| Raw articles | `articles` | headline, url_norm, status, attempts, last_error, content chars |
| Rejected content | `bad_content` | paywall/too_short/non_english/duplicate rejects with excerpts |
| Fundamentals | `fundamentals` | latest price/target/rating per ticker |
| Clean articles | `clean_articles` + `clean_runs` | headline_clean vs text, text_source, dedupe counts |
| Scores | `sentiment_scores` ⋈ `clean_articles` + coverage | per-row label/confidence/model; scored vs clean per model |
| Distribution | `report.compute_breakdown` | % neg/neu/pos + mean confidence for ticker × model |
| Disagreements | `compare_models.fetch_shared` | top disagreement rows by \|delta\| |
| Checks | `correctness_checks` | canonical labels, pinned model tags, no dup/orphan scores, coverage, single TEXT_SOURCE |
| Reports | `reports/` | generated markdown listed, PNG charts in a gallery |

All SQL lives in `queries.py` as pure functions returning list-of-dicts, so
`tests/test_dashboard.py` exercises them without Gradio installed.

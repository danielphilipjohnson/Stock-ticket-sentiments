# FINDINGS — first real end-to-end run (SLGL, 2026-12-18)

Real run: `uv run python analyze.py SLGL --force`, then `sentiment.py --all` +
`compare_models.py --ticker SLGL`. 12 finviz headlines scraped for SLGL on
2026-12-18, cleaned, scored by the two models used in that run on CPU, reported.
Raw outputs committed under `examples/` (`SLGL_2026-12-18.md`,
`model_comparison_2026-12-18.md`; charts `SLGL_2026-12-18_*.png`).

## Evaluation status

The 16.7% figure below is inter-model agreement, **not accuracy**. This run had
no human-labelled ground truth and predates the FinBERT addition, so it does not
establish which model performs best. `compare_models.py --labels <csv>` now
evaluates CardiffNLP, FinBERT, and DistilBERT on identical human-labelled rows;
no labelled evaluation result is claimed here until that dataset is supplied.

## Sentiment breakdown (cardiffnlp@3216a57, primary)

| label | count | pct |
| --- | --- | --- |
| negative | 1 | 8.3% |
| neutral | 10 | 83.3% |
| positive | 1 | 8.3% |

mean confidence 0.823. Over time: single day (2026-12-18), daily mean score
+0.000. See `examples/SLGL_2026-12-18_breakdown.png` and
`examples/SLGL_2026-12-18_timeline.png`.

## Where the two models diverge (verbatim disagreement rows)

Agreement rate across the 12 shared rows: **16.7%**; strong disagreement
(positive vs negative): 0.0%. distilbert (sst-2, 2-class, movie-review
training) has no neutral class, so everything cardiffnlp calls neutral gets
forced to positive (6 rows) or negative (4 rows).

The most interesting rows:

1. **"Sol-Gel Technologies Announces FDA Approval of TWYNEO®"** — cardiffnlp
   neutral 0.68 vs distilbert **negative** 0.62. An FDA approval read as
   negative: sst-2's movie-review training misreads corporate/clinical
   phrasing. This is the clearest case for the cardiffnlp primary choice.
2. **"Sol-Gel Acquires Patidegib, a Phase 3, FDA-Breakthrough-Designated
   Orphan Product Candidate to Pursue Potential Market of Over $300
   Million"** — cardiffnlp neutral 0.78 vs distilbert negative 0.92.
3. **"Sol-Gel Announces 180-Day Extension to Regain Compliance with Nasdaq
   Minimum Bid Requirement"** — cardiffnlp neutral 0.90 vs distilbert
   negative 0.99. Genuinely bad news that the news-tone model still calls
   neutral; distilbert is closer to the human read here.
4. **"Sol-Gel Technologies and Galderma Announce Exclusive Licenses for the
   Commercialization of EPSOLAY® and TWYNEO® in the United States"** —
   cardiffnlp neutral 0.86 vs distilbert negative 0.86, dead-even
   confidence.
5. **Routine earnings PRs** (e.g. "Sol-Gel Reports Second Quarter 2024
   Financial Results and Provides Corporate Updates") — cardiffnlp neutral
   0.91 vs distilbert positive 0.98. Boilerplate results wires read as
   positive by sst-2; cardiffnlp's neutral class absorbs them.

## Press-release bias, quantified

10 of 12 headlines are PR wires (GlobeNewswire/Zacks), as the report's bias
note predicts for a small biotech. With a neutral class available,
cardiffnlp reads 83.3% of them neutral and only 8.3% positive — the skew
does not inflate the primary model's positive share on this sample. But when
neutral is unavailable, distilbert forces **7/12 (58%) positive** — the
promotional skew shows up as forced positivity in any 2-class model.

## Performance

Total pipeline 51.7s for SLGL: ingest 0.8s, content 9.0s, clean 0.0s, score
40.8s (12 headlines, CPU, first run incl. 501MB model download), report
1.1s. Per-report CPU time is far under the 60s hire-trigger budget; the
watchlist trigger (10 tickers/session) was not hit.

## Limitations (honest)

- n=12 headlines, one ticker, one day — a smoke run, not a study.
- Scoring input is headlines only (`TEXT_SOURCE=headline`); 512-token
  truncation never binds on headlines but would on full content.
- Fundamentals parsed only partially: analyst rating "Downgrade" came
  through, but price/target were `None` for this scrape.
- finviz feed is press-release-heavy for SLGL; the bias note is in every
  report, quantified above.
- distilbert sst-2 has no neutral class, so its distribution is not
  comparable to cardiffnlp's.

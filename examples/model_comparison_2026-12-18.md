# Model comparison (2026-12-18)
primary: `cardiffnlp@3216a57` vs secondary: `distilbert@714eb0f`

## Coverage

- clean_articles rows: 12
- scored by both models: 12
- only cardiffnlp@3216a57: 0 (run `sentiment.py --model cardiffnlp` to fill)
- only distilbert@714eb0f: 0 (run `sentiment.py --model distilbert` to fill)

## Agreement

- shared rows compared: 12
- agreement rate: 16.7%
- strong disagreement (positive vs negative): 0.0%

## Confusion matrix (rows = primary, cols = secondary)

| primary \ secondary | negative | positive |
| --- | --- | --- |
| negative | 1 | 0 |
| neutral | 4 | 6 |
| positive | 0 | 1 |

## Primary stats

mean confidence: 0.823

| label | count |
| --- | --- |
| negative | 1 |
| neutral | 10 |
| positive | 1 |

## Secondary stats

mean confidence: 0.939

| label | count |
| --- | --- |
| negative | 5 |
| neutral | 0 |
| positive | 7 |

## Disagreements (sorted by |delta|, then confidence gap)

| clean_id | ticker | published_at | headline | primary | conf | secondary | conf | delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | SLGL | 2026-12-18T12:00:00+00:00 | Sol-Gel Reports Full-Year 2022 Financial Results and Corporate Developments | neutral | 0.85 | positive | 0.99 | -1 |
| 10 | SLGL | 2026-12-18T12:00:00+00:00 | Sol-Gel Acquires Patidegib, a Phase 3, FDA-Breakthrough-Designated Orphan Product Candidate to Pursue Potential Market of Over $300 Million | neutral | 0.78 | negative | 0.92 | +1 |
| 3 | SLGL | 2026-12-18T12:00:00+00:00 | Sol-Gel Announces 180-Day Extension to Regain Compliance with Nasdaq Minimum Bid Requirement | neutral | 0.90 | negative | 0.99 | +1 |
| 8 | SLGL | 2026-12-18T12:00:00+00:00 | Sol-Gel Technologies Reports First Quarter 2023 Financial Results and Provides Corporate Update | neutral | 0.89 | positive | 0.98 | -1 |
| 6 | SLGL | 2026-12-18T12:00:00+00:00 | Sol-Gel Reports First Quarter 2024 Financial Results and Provides Corporate Updates | neutral | 0.91 | positive | 0.99 | -1 |
| 7 | SLGL | 2026-12-18T12:00:00+00:00 | Sol-Gel Technologies Reports Second Quarter 2023 Financial Results and Provides Corporate Update | neutral | 0.90 | positive | 0.97 | -1 |
| 5 | SLGL | 2026-12-18T12:00:00+00:00 | Sol-Gel Reports Second Quarter 2024 Financial Results and Provides Corporate Updates | neutral | 0.91 | positive | 0.98 | -1 |
| 4 | SLGL | 2026-12-18T12:00:00+00:00 | Sol-Gel Reports Third Quarter 2024 Financial Results and Provides Corporate Updates | neutral | 0.91 | positive | 0.98 | -1 |
| 12 | SLGL | 2026-12-18T14:15:00+00:00 | Sol-Gel Technologies Announces FDA Approval of TWYNEO® | neutral | 0.68 | negative | 0.62 | +1 |
| 1 | SLGL | 2026-12-18T10:00:00+00:00 | Sol-Gel Technologies and Galderma Announce Exclusive Licenses for the Commercialization of EPSOLAY® and TWYNEO® in the United States | neutral | 0.86 | negative | 0.86 | +1 |

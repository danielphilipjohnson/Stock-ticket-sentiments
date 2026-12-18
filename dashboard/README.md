# Market Intelligence dashboard

The product dashboard is a Next.js + TypeScript frontend in `web/` with a
read-only FastAPI backend in `dashboard/api.py`. The existing Python pipeline
and SQLite database remain the analytical backend. The original Gradio data
inspector is still available separately.

## Run locally

Run the ingestion, cleaning, and scoring stages first so the database contains
real data. Then start the API from the repository root:

```bash
uv venv
uv pip install -r requirements.txt
uv run python -m dashboard.api --db data/sentiment.db
```

To include human-labelled performance, pass the same CSV used by the model
comparison command:

```bash
uv run python -m dashboard.api --db data/sentiment.db --labels my_labels.csv
```

The CSV contains `clean_id,label` rows; `examples/human_labels_template.csv`
is the starting point. In a second terminal:

```bash
cd web
npm ci
npm run dev
```

Open [http://127.0.0.1:3000](http://127.0.0.1:3000). The API listens on
`127.0.0.1:8000` by default. To use another loopback port:

```bash
uv run python -m dashboard.api --port 8765
cd web
NEXT_PUBLIC_API_URL=http://127.0.0.1:8765 npm run dev
```

For a production build:

```bash
cd web
npm run typecheck
npm test
npm run build
npm start
```

## Product views

| View | Data | Purpose |
| --- | --- | --- |
| Portfolio overview | `articles`, `clean_articles`, `sentiment_scores` | Real tracked-company, analysed-news, positive-share, and three-model agreement counts |
| Company intelligence | Primary-model scores grouped by UTC day | Aggregate label, mean score, confidence, distribution, and sentiment trend |
| Latest news | Clean articles joined to same-source model scores | Primary and alternative labels, confidence, source, and timestamp |
| Model explainability | Prediction pairs, label spaces, confidence, optional human label | Observed disagreement reasons, confidence gap, correctness, and rule-based headline topics |
| Human-labelled evaluation | `compare_models.py` metrics | Accuracy, macro F1, per-class metrics, coverage, and selectable confusion matrices |

The explanation view is deliberately honest about its limits. It explains
prediction and label-space differences; it does **not** claim attention weights
or causal feature attribution. Headline topics are transparent keyword context,
not features used by the transformer models. Agreement is shown separately
from correctness against a human label.

Empty states are used when the database or labelled CSV is absent. The UI does
not substitute illustrative figures for live pipeline data.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | API and read-only database health |
| `GET /api/models` | Pinned model metadata |
| `GET /api/companies` | Available tickers |
| `GET /api/overview` | Portfolio-level real counts |
| `GET /api/companies/{ticker}/sentiment?model=cardiffnlp` | Company summary and daily trend |
| `GET /api/news?ticker=SLGL&alternative=finbert&limit=50` | Side-by-side news predictions |
| `GET /api/news/{clean_id}/explanation?alternative=finbert` | Comparison explanation and headline context |
| `GET /api/evaluation?ticker=SLGL` | Labelled metrics, optionally scoped to one company |

Interactive API documentation is available at `/docs` on the loopback API.

## Safety and verification

The API opens SQLite with `mode=ro`, binds only to `127.0.0.1`, and allows CORS
only from the loopback Next.js origins. Next.js also binds to `127.0.0.1` in its
dev and start scripts. No public sharing or tunnel is configured.

```bash
uv run python -m unittest discover -s tests -v
cd web
npm run typecheck
npm test
npm run build
```

## Legacy Gradio inspector

The original multi-tab database inspector remains available for debugging:

```bash
uv run python -m dashboard --db data/sentiment.db --reports reports/ --port 7860
```

It also uses a read-only database connection and binds only to localhost.

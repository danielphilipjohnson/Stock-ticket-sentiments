"""Loopback-only FastAPI backend for the Next.js product dashboard."""

import argparse
import sqlite3
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

import compare_models
import db
from dashboard import product_queries
from report import LABEL_ORDER

DEFAULT_PORT = 8000
LOOPBACK_ORIGINS = [
    "http://127.0.0.1:3000",
    "http://localhost:3000",
]


def ro_conn(db_path):
    path = Path(db_path)
    uri = f"file:{path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def create_app(db_path, labels_path=None):
    labels = compare_models.load_human_labels(labels_path) if labels_path else {}
    app = FastAPI(title="Market Intelligence API", version="1.0.0")
    app.state.db_path = str(db_path)
    app.state.labels = labels
    app.add_middleware(
        CORSMiddleware,
        allow_origins=LOOPBACK_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["Content-Type"],
    )

    def get_conn():
        try:
            conn = ro_conn(app.state.db_path)
        except sqlite3.Error as exc:
            raise HTTPException(status_code=503, detail="Sentiment database is unavailable") from exc
        try:
            yield conn
        finally:
            conn.close()

    def alternative_model(alternative):
        alternatives = [
            key for key in compare_models.EVALUATION_MODELS
            if key != product_queries.PRIMARY_MODEL
        ]
        if alternative not in alternatives:
            raise HTTPException(
                status_code=422,
                detail=f"alternative must be one of {alternatives}",
            )
        return alternative

    @app.get("/api/health")
    def health(conn: sqlite3.Connection = Depends(get_conn)):
        conn.execute("SELECT 1").fetchone()
        return {"status": "ok", "database": "read-only"}

    @app.get("/api/models")
    def models():
        return {
            "primary": product_queries.PRIMARY_MODEL,
            "models": product_queries.all_model_metadata(),
        }

    @app.get("/api/companies")
    def companies(conn: sqlite3.Connection = Depends(get_conn)):
        tickers = [row["ticker"] for row in conn.execute(
            "SELECT DISTINCT ticker FROM articles ORDER BY ticker").fetchall()]
        return {"companies": [{"ticker": ticker} for ticker in tickers]}

    @app.get("/api/overview")
    def overview(conn: sqlite3.Connection = Depends(get_conn)):
        return {
            **product_queries.overview(conn),
            "evaluation_configured": bool(app.state.labels),
            "labelled_news": len(app.state.labels),
        }

    @app.get("/api/companies/{ticker}/sentiment")
    def company_sentiment(
        ticker: str,
        model: str = product_queries.PRIMARY_MODEL,
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        if model not in compare_models.EVALUATION_MODELS:
            raise HTTPException(status_code=422, detail="unknown model")
        return product_queries.company_sentiment(conn, ticker, model)

    @app.get("/api/news")
    def news(
        ticker: str | None = None,
        alternative: str = product_queries.DEFAULT_ALTERNATIVE_MODEL,
        limit: int = Query(default=50, ge=1, le=100),
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        alternative = alternative_model(alternative)
        items = product_queries.fetch_news(conn, ticker=ticker, limit=limit)
        for item in items:
            item["human_label"] = app.state.labels.get(item["clean_id"])
        return {
            "ticker": ticker.upper() if ticker else None,
            "primary_model": product_queries.model_metadata(product_queries.PRIMARY_MODEL),
            "alternative_model": product_queries.model_metadata(alternative),
            "items": items,
        }

    @app.get("/api/news/{clean_id}/explanation")
    def explanation(
        clean_id: int,
        alternative: str = product_queries.DEFAULT_ALTERNATIVE_MODEL,
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        alternative = alternative_model(alternative)
        items = product_queries.fetch_news(conn, clean_id=clean_id, limit=1)
        if not items:
            raise HTTPException(status_code=404, detail="news item not found")
        return product_queries.build_explanation(
            items[0],
            alternative,
            human_label=app.state.labels.get(clean_id),
        )

    @app.get("/api/evaluation")
    def evaluation(
        ticker: str | None = None,
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        if not app.state.labels:
            return {
                "configured": False,
                "ticker": ticker.upper() if ticker else None,
                "models": product_queries.all_model_metadata(),
                "label_order": LABEL_ORDER,
                "coverage": None,
                "metrics": {},
            }
        rows, coverage = compare_models.fetch_labelled_scores(
            conn,
            app.state.labels,
            ticker=ticker,
        )
        metrics = compare_models.compute_evaluation(rows)
        return {
            "configured": True,
            "ticker": ticker.upper() if ticker else None,
            "models": product_queries.all_model_metadata(),
            "label_order": LABEL_ORDER,
            "coverage": coverage,
            "metrics": metrics,
        }

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m dashboard.api",
        description="Loopback-only read-only API for the Next.js product dashboard",
    )
    parser.add_argument("--db", default=str(db.DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
    parser.add_argument("--labels", help="human-labelled CSV with clean_id,label columns")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    import uvicorn
    uvicorn.run(create_app(args.db, args.labels), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()

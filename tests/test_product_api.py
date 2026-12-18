import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import clean
import db
import sentiment
import util
from dashboard import product_queries
from dashboard.api import create_app, ro_conn

ROWS = [
    {
        "headline": "FDA approval announced",
        "ticker": "SLGL",
        "date": "2026-12-01",
        "human": "positive",
        "predictions": {
            "cardiffnlp": ("neutral", 0.68),
            "finbert": ("positive", 0.91),
            "distilbert": ("negative", 0.62),
        },
    },
    {
        "headline": "Nasdaq compliance extension",
        "ticker": "SLGL",
        "date": "2026-12-02",
        "human": "negative",
        "predictions": {
            "cardiffnlp": ("neutral", 0.90),
            "finbert": ("negative", 0.88),
            "distilbert": ("negative", 0.99),
        },
    },
    {
        "headline": "Quarterly results reported",
        "ticker": "AAPL",
        "date": "2026-12-03",
        "human": "neutral",
        "predictions": {
            "cardiffnlp": ("neutral", 0.81),
            "finbert": ("neutral", 0.84),
            "distilbert": ("positive", 0.70),
        },
    },
    {
        "headline": "Major contract awarded",
        "ticker": "SLGL",
        "date": "2026-12-04",
        "human": "positive",
        "predictions": {
            "cardiffnlp": ("positive", 0.95),
            "finbert": ("positive", 0.93),
            "distilbert": ("positive", 0.90),
        },
    },
]


class ProductApiTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "sentiment.db")
        self.conn = db.get_conn(self.db_path)
        for row in ROWS:
            url = f"https://example.com/{row['headline'].replace(' ', '-')}"
            self.conn.execute(
                """INSERT INTO articles
                   (ticker, url, url_norm, headline, headline_hash, source, published_date,
                    published_time, discovered_at, status, attempts)
                   VALUES (?, ?, ?, ?, ?, 'Reuters', ?, '09:30AM', ?, 'pending', 0)""",
                (
                    row["ticker"], url, url, row["headline"], "h" + url,
                    row["date"], util.iso(util.utcnow()),
                ),
            )
        self.conn.commit()
        clean.build_clean_articles(self.conn)
        clean_rows = self.conn.execute("SELECT id, headline_clean FROM clean_articles").fetchall()
        self.clean_ids = {row["headline_clean"]: row["id"] for row in clean_rows}
        for row in ROWS:
            for model_key, (label, confidence) in row["predictions"].items():
                self.conn.execute(
                    """INSERT INTO sentiment_scores
                       (clean_id, model, label, confidence, scored_at, text_source)
                       VALUES (?, ?, ?, ?, ?, 'headline')""",
                    (
                        self.clean_ids[row["headline"]], sentiment.model_tag(model_key),
                        label, confidence, util.iso(util.utcnow()),
                    ),
                )
        self.conn.commit()
        self.labels_path = Path(self.tmp.name) / "labels.csv"
        self.labels_path.write_text(
            "clean_id,label\n" + "".join(
                f"{self.clean_ids[row['headline']]},{row['human']}\n" for row in ROWS
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def make_client(self, with_labels=True):
        return TestClient(create_app(
            self.db_path,
            self.labels_path if with_labels else None,
        ))

    def test_overview_uses_real_counts(self):
        with self.make_client() as client:
            response = client.get("/api/overview")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["tracked_companies"], 2)
        self.assertEqual(data["news_analysed"], 4)
        self.assertEqual(data["scored_news"], 4)
        self.assertEqual(data["positive_news_pct"], 25.0)
        self.assertEqual(data["shared_model_rows"], 4)
        self.assertEqual(data["model_agreement_pct"], 25.0)
        self.assertEqual(data["labelled_news"], 4)
        self.assertTrue(data["evaluation_configured"])

    def test_company_sentiment_trend_and_distribution(self):
        with self.make_client() as client:
            response = client.get("/api/companies/slgl/sentiment")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["ticker"], "SLGL")
        self.assertEqual(data["total"], 3)
        self.assertAlmostEqual(data["score"], 1 / 3)
        self.assertEqual(data["label"], "positive")
        self.assertEqual(len(data["trend"]), 3)
        self.assertEqual(data["distribution"]["neutral"]["count"], 2)
        self.assertEqual(data["distribution"]["positive"]["count"], 1)
        self.assertEqual(data["latest"]["headline"], "Major contract awarded")

    def test_news_contains_side_by_side_predictions(self):
        with self.make_client() as client:
            response = client.get("/api/news?ticker=slgl&alternative=distilbert&limit=2")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["ticker"], "SLGL")
        self.assertEqual(data["alternative_model"]["key"], "distilbert")
        self.assertEqual(len(data["items"]), 2)
        first = data["items"][0]
        self.assertEqual(first["headline"], "Major contract awarded")
        self.assertEqual(first["predictions"]["cardiffnlp"]["label"], "positive")
        self.assertEqual(first["predictions"]["finbert"]["confidence"], 0.93)
        self.assertEqual(first["human_label"], "positive")
        self.assertEqual(first["source_url"], "https://example.com/Major-contract-awarded")

    def test_explanation_covers_label_space_confidence_and_human_label(self):
        clean_id = self.clean_ids["FDA approval announced"]
        with self.make_client() as client:
            response = client.get(f"/api/news/{clean_id}/explanation?alternative=distilbert")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["primary"]["label"], "neutral")
        self.assertEqual(data["alternative"]["label"], "negative")
        self.assertAlmostEqual(data["confidence_gap"], 0.06)
        self.assertTrue(any("binary label space" in reason for reason in data["reasons"]))
        self.assertTrue(any("more confident" in reason for reason in data["reasons"]))
        self.assertEqual(data["human"]["label"], "positive")
        self.assertFalse(data["human"]["cardiffnlp_correct"])
        self.assertFalse(data["human"]["distilbert_correct"])
        self.assertIn("FDA & regulatory", [signal["topic"] for signal in data["signals"]])
        self.assertIn("not attention weights", data["disclaimer"])

    def test_explanation_distinguishes_agreement_from_correctness(self):
        clean_id = self.clean_ids["Major contract awarded"]
        with self.make_client() as client:
            response = client.get(f"/api/news/{clean_id}/explanation?alternative=finbert")
        data = response.json()
        self.assertTrue(any("no label disagreement" in reason for reason in data["reasons"]))
        self.assertTrue(data["human"]["cardiffnlp_correct"])
        self.assertTrue(data["human"]["finbert_correct"])

    def test_evaluation_endpoint_uses_human_labels(self):
        with self.make_client() as client:
            response = client.get("/api/evaluation")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["configured"])
        self.assertEqual(data["coverage"]["labelled"], 4)
        self.assertEqual(data["coverage"]["evaluated"], 4)
        self.assertEqual(set(data["metrics"]), {"cardiffnlp", "finbert", "distilbert"})
        self.assertEqual(data["metrics"]["finbert"]["accuracy"], 1.0)
        self.assertEqual(data["metrics"]["finbert"]["macro_f1"], 1.0)
        self.assertEqual(data["metrics"]["cardiffnlp"]["accuracy"], 0.5)
        self.assertEqual(data["metrics"]["distilbert"]["accuracy"], 0.5)

    def test_evaluation_can_filter_to_one_company(self):
        with self.make_client() as client:
            response = client.get("/api/evaluation?ticker=slgl")
        data = response.json()
        self.assertEqual(data["ticker"], "SLGL")
        self.assertEqual(data["coverage"]["labelled"], 3)
        self.assertEqual(data["coverage"]["evaluated"], 3)

    def test_evaluation_empty_state_when_labels_are_not_configured(self):
        with self.make_client(with_labels=False) as client:
            response = client.get("/api/evaluation")
        data = response.json()
        self.assertFalse(data["configured"])
        self.assertIsNone(data["coverage"])
        self.assertEqual(data["metrics"], {})

    def test_stale_text_source_scores_are_not_presented_as_comparable(self):
        clean_id = self.clean_ids["Major contract awarded"]
        self.conn.execute(
            "UPDATE sentiment_scores SET text_source='content_first' WHERE clean_id=? AND model=?",
            (clean_id, sentiment.model_tag("finbert")),
        )
        self.conn.commit()
        item = product_queries.fetch_news(self.conn, clean_id=clean_id, limit=1)[0]
        self.assertIsNone(item["predictions"]["finbert"])
        self.assertIsNotNone(item["predictions"]["cardiffnlp"])

    def test_topic_signals_are_transparent_rule_based_context(self):
        signals = product_queries.extract_topic_signals("CEO resigns amid debt and bankruptcy warning")
        topics = {signal["topic"] for signal in signals}
        self.assertTrue({"Executive changes", "Debt & liquidity", "Bankruptcy warnings"}.issubset(topics))

    def test_missing_prediction_is_not_marked_incorrect(self):
        clean_id = self.clean_ids["Major contract awarded"]
        self.conn.execute(
            "UPDATE sentiment_scores SET text_source='content_first' WHERE clean_id=? AND model=?",
            (clean_id, sentiment.model_tag("finbert")),
        )
        self.conn.commit()
        item = product_queries.fetch_news(self.conn, clean_id=clean_id, limit=1)[0]
        explanation = product_queries.build_explanation(
            item,
            "finbert",
            human_label="positive",
        )
        self.assertTrue(explanation["human"]["cardiffnlp_correct"])
        self.assertNotIn("finbert_correct", explanation["human"])

    def test_cors_is_limited_to_loopback_origins(self):
        with self.make_client() as client:
            allowed = client.get("/api/overview", headers={"Origin": "http://127.0.0.1:3000"})
            rejected = client.get("/api/overview", headers={"Origin": "https://example.com"})
        self.assertEqual(allowed.headers["access-control-allow-origin"], "http://127.0.0.1:3000")
        self.assertNotIn("access-control-allow-origin", rejected.headers)

    def test_health_companies_and_models(self):
        with self.make_client() as client:
            self.assertEqual(client.get("/api/health").json()["status"], "ok")
            companies = client.get("/api/companies").json()["companies"]
            models = client.get("/api/models").json()
        self.assertEqual(companies, [{"ticker": "AAPL"}, {"ticker": "SLGL"}])
        self.assertEqual(models["primary"], "cardiffnlp")
        self.assertEqual(len(models["models"]), 3)

    def test_validation_and_missing_rows(self):
        with self.make_client() as client:
            self.assertEqual(client.get("/api/news?limit=0").status_code, 422)
            self.assertEqual(client.get("/api/news?alternative=cardiffnlp").status_code, 422)
            self.assertEqual(client.get("/api/news/99999/explanation").status_code, 404)

    def test_connection_is_read_only(self):
        conn = ro_conn(self.db_path)
        try:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("CREATE TABLE forbidden (id INTEGER)")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()

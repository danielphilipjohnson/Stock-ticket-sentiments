"""Opt-in integration test for sentiment.py against a real tiny HF model.

Skipped by default; enable with RUN_HF_TESTS=1 (requires network + torch/transformers).
Scores 2-3 fixed strings with the pinned distilbert sst-2 model and asserts:
labels are canonical, model column equals name@<pinned rev>, and a rerun scores 0 new rows.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import clean
import db
import sentiment
import util

RUN_HF = os.environ.get("RUN_HF_TESTS", "") == "1"


@unittest.skipUnless(RUN_HF, "set RUN_HF_TESTS=1 to run HF integration tests (needs network + deps)")
class TestHfIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "sentiment.db")
        self.conn = db.get_conn(self.db_path)
        for headline in (
            "Markets rally sharply as tech stocks surge to new highs",
            "Company plunges after reporting weak quarterly earnings and guidance",
            "Analysts remain cautiously neutral on the stock outlook",
        ):
            self.conn.execute(
                """INSERT INTO articles
                   (ticker, url, url_norm, headline, headline_hash, source, published_date,
                    published_time, discovered_at, status, attempts)
                   VALUES (?, ?, ?, ?, ?, 'Test', '2026-12-03', '09:30AM', ?, 'pending', 0)""",
                ("slgl", f"https://example.com/{abs(hash(headline)) % 10**8}",
                 f"https://example.com/{abs(hash(headline)) % 10**8}",
                 headline, "h" + str(abs(hash(headline))), util.iso(util.utcnow())),
            )
        self.conn.commit()
        clean.build_clean_articles(self.conn)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def test_real_model_scores_canonical_labels_and_is_idempotent(self):
        first = sentiment.score_pending(self.conn, "distilbert", progress=lambda m: None)
        self.assertEqual(first["scored"], 3)
        self.assertEqual(first["model"], "distilbert@714eb0f")
        rows = self.conn.execute(
            "SELECT label, model, text_source FROM sentiment_scores ORDER BY clean_id"
        ).fetchall()
        for r in rows:
            self.assertIn(r["label"], sentiment.CANONICAL_LABELS)
            self.assertEqual(r["model"], "distilbert@714eb0f")
            self.assertEqual(r["text_source"], "headline")
        second = sentiment.score_pending(self.conn, "distilbert", progress=lambda m: None)
        self.assertEqual(second["scored"], 0)
        n = self.conn.execute("SELECT COUNT(*) n FROM sentiment_scores").fetchone()["n"]
        self.assertEqual(n, 3)


if __name__ == "__main__":
    unittest.main()

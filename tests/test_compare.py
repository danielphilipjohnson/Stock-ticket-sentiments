import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import clean
import compare_models
import db
import sentiment
import util


def seed_article(conn, headline, *, ticker="slgl", pdate="2026-12-03", ptime="09:30AM"):
    url = f"https://example.com/{abs(hash((headline, pdate, ptime, ticker))) % 10**9}"
    cur = conn.execute(
        """INSERT INTO articles
           (ticker, url, url_norm, headline, headline_hash, source, published_date,
            published_time, discovered_at, status, attempts)
           VALUES (?, ?, ?, ?, ?, 'Reuters', ?, ?, ?, 'pending', 0)""",
        (ticker, url, url, headline, "h" + url, pdate, ptime, util.iso(util.utcnow())),
    )
    conn.commit()
    return cur.lastrowid


class TempDbTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "sentiment.db")
        self.conn = db.get_conn(self.db_path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def seed_both_models(self, rows):
        for headline, plabel, slabel, pconf, sconf in rows:
            seed_article(self.conn, headline)
        clean.build_clean_articles(self.conn)
        clean_rows = self.conn.execute("SELECT id FROM clean_articles ORDER BY id").fetchall()
        for (headline, plabel, slabel, pconf, sconf), crow in zip(rows, clean_rows):
            for key, label, conf in (("cardiffnlp", plabel, pconf), ("distilbert", slabel, sconf)):
                self.conn.execute(
                    "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at) VALUES (?,?,?,?,?)",
                    (crow["id"], sentiment.model_tag(key), label, conf, util.iso(util.utcnow())),
                )
        self.conn.commit()


ROWS = [
    ("Shares surge on approval", "positive", "positive", 0.97, 0.95),
    ("Company neutral update", "neutral", "positive", 0.70, 0.60),
    ("Stock plunges on weak data", "negative", "negative", 0.92, 0.88),
    ("Rally fades late", "positive", "negative", 0.85, 0.90),
]


class TestCompare(TempDbTestCase):
    def setUp(self):
        super().setUp()
        self.seed_both_models(ROWS)

    def _shared(self, ticker=None):
        return compare_models.fetch_shared(
            self.conn, sentiment.model_tag("cardiffnlp"), sentiment.model_tag("distilbert"), ticker=ticker)

    def test_agreement_and_strong_disagreement(self):
        comp = compare_models.compute_comparison(self._shared())
        self.assertEqual(comp["n"], 4)
        self.assertAlmostEqual(comp["agreement_rate"], 0.5)
        self.assertAlmostEqual(comp["strong_disagreement_rate"], 0.25)

    def test_confusion_matrix_is_3x2(self):
        comp = compare_models.compute_comparison(self._shared())
        self.assertEqual(set(comp["confusion"]), {"negative", "neutral", "positive"})
        self.assertEqual(comp["confusion"]["positive"], {"negative": 1, "positive": 1})
        self.assertEqual(comp["confusion"]["neutral"], {"negative": 0, "positive": 1})
        self.assertEqual(comp["confusion"]["negative"]["negative"], 1)

    def test_disagreement_table_sorted_by_delta_then_gap(self):
        comp = compare_models.compute_comparison(self._shared())
        self.assertEqual(len(comp["disagreements"]), 2)
        first = comp["disagreements"][0]
        self.assertEqual(first["delta"], 2)
        self.assertEqual(first["headline"], "Rally fades late")

    def test_per_model_stats(self):
        comp = compare_models.compute_comparison(self._shared())
        self.assertEqual(comp["stats"]["primary"]["distribution"]["positive"], 2)
        self.assertEqual(comp["stats"]["secondary"]["distribution"]["neutral"], 0)
        self.assertAlmostEqual(comp["stats"]["secondary"]["mean_confidence"], (0.95 + 0.60 + 0.88 + 0.90) / 4)

    def test_coverage_counts(self):
        cov = compare_models.fetch_coverage(
            self.conn, sentiment.model_tag("cardiffnlp"), sentiment.model_tag("distilbert"))
        self.assertEqual(cov, {"clean_total": 4, "both": 4, "only_primary": 0, "only_secondary": 0})

    def test_ticker_filter(self):
        seed_article(self.conn, "TSLA headline", ticker="tsla")
        clean.build_clean_articles(self.conn)
        row = self.conn.execute("SELECT id FROM clean_articles WHERE ticker='TSLA'").fetchone()
        for key in ("cardiffnlp", "distilbert"):
            self.conn.execute(
                "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at) VALUES (?,?,?,?,?)",
                (row["id"], sentiment.model_tag(key), "positive", 0.9, util.iso(util.utcnow())),
            )
        self.conn.commit()
        rows = self._shared(ticker="tsla")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ticker"], "TSLA")

    def test_sample_is_deterministic(self):
        rows = self._shared()
        a = random.Random(compare_models.SAMPLE_SEED).sample(rows, 2)
        b = random.Random(compare_models.SAMPLE_SEED).sample(rows, 2)
        self.assertEqual([r["clean_id"] for r in a], [r["clean_id"] for r in b])

    def test_markdown_report(self):
        comp = compare_models.compute_comparison(self._shared())
        cov = compare_models.fetch_coverage(
            self.conn, sentiment.model_tag("cardiffnlp"), sentiment.model_tag("distilbert"))
        md = compare_models.render_markdown(comp, cov, "2026-12-04", "cardiffnlp@a", "distilbert@b")
        for needle in ("agreement rate: 50.0%", "Confusion matrix", "Rally fades late", "negative | positive"):
            self.assertIn(needle, md)

    def test_cli_writes_report(self):
        self.conn.close()
        out = os.path.join(self.tmp.name, "reports")
        rc = compare_models.main(["--db", self.db_path, "--out", out])
        self.assertEqual(rc, 0)
        files = os.listdir(out)
        self.assertTrue(any(f.startswith("model_comparison_") and f.endswith(".md") for f in files))


class TestConfusionMatrixColumns(TempDbTestCase):
    def test_columns_derived_from_3class_secondary(self):
        seed_article(self.conn, "Shares surge on approval")
        seed_article(self.conn, "Stock flat on update")
        seed_article(self.conn, "Stock plunges on weak data")
        clean.build_clean_articles(self.conn)
        clean_rows = self.conn.execute("SELECT id FROM clean_articles ORDER BY id").fetchall()
        primary_labels = ["positive", "neutral", "negative"]
        secondary_labels = ["positive", "neutral", "negative"]
        for crow, plabel, slabel in zip(clean_rows, primary_labels, secondary_labels):
            for key, label in (("cardiffnlp", plabel), ("distilbert", slabel)):
                self.conn.execute(
                    "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at) VALUES (?,?,?,?,?)",
                    (crow["id"], sentiment.model_tag(key), label, 0.9, util.iso(util.utcnow())),
                )
        self.conn.commit()
        rows = compare_models.fetch_shared(
            self.conn, sentiment.model_tag("cardiffnlp"), sentiment.model_tag("distilbert"))
        comp = compare_models.compute_comparison(rows)
        self.assertEqual(comp["confusion_cols"], ["negative", "neutral", "positive"])
        self.assertEqual(set(comp["confusion"]["positive"]), {"negative", "neutral", "positive"})
        self.assertEqual(comp["confusion"]["positive"]["positive"], 1)

    def test_columns_derived_from_2class_secondary_unchanged(self):
        seed_article(self.conn, "Shares surge on approval")
        seed_article(self.conn, "Stock plunges on weak data")
        clean.build_clean_articles(self.conn)
        clean_rows = self.conn.execute("SELECT id FROM clean_articles ORDER BY id").fetchall()
        for crow, slabel in zip(clean_rows, ["positive", "negative"]):
            for key, label in (("cardiffnlp", "positive" if slabel == "positive" else "negative"),
                               ("distilbert", slabel)):
                self.conn.execute(
                    "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at) VALUES (?,?,?,?,?)",
                    (crow["id"], sentiment.model_tag(key), label, 0.9, util.iso(util.utcnow())),
                )
        self.conn.commit()
        rows = compare_models.fetch_shared(
            self.conn, sentiment.model_tag("cardiffnlp"), sentiment.model_tag("distilbert"))
        comp = compare_models.compute_comparison(rows)
        self.assertEqual(comp["confusion_cols"], ["negative", "positive"])


class TestMarkdownEscaping(TempDbTestCase):
    def test_escapes_pipes_in_disagreement_headlines(self):
        seed_article(self.conn, "SLGL | upgrade | announced")
        clean.build_clean_articles(self.conn)
        crow = self.conn.execute("SELECT id FROM clean_articles").fetchone()
        for key, label, conf in (("cardiffnlp", "positive", 0.9), ("distilbert", "negative", 0.85)):
            self.conn.execute(
                "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at) VALUES (?,?,?,?,?)",
                (crow["id"], sentiment.model_tag(key), label, conf, util.iso(util.utcnow())),
            )
        self.conn.commit()
        rows = compare_models.fetch_shared(
            self.conn, sentiment.model_tag("cardiffnlp"), sentiment.model_tag("distilbert"))
        comp = compare_models.compute_comparison(rows)
        cov = compare_models.fetch_coverage(
            self.conn, sentiment.model_tag("cardiffnlp"), sentiment.model_tag("distilbert"))
        md = compare_models.render_markdown(comp, cov, "2026-12-04", "cardiffnlp@a", "distilbert@b")
        self.assertIn("SLGL \\| upgrade \\| announced", md)
        self.assertNotIn("| SLGL | upgrade |", md)


if __name__ == "__main__":
    unittest.main()

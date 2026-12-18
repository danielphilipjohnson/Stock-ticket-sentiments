import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import clean
import db
import report
import sentiment
import util


def seed_article(conn, headline, *, ticker="slgl", published_date="2026-12-03",
                 published_time="09:30AM"):
    url = f"https://example.com/{abs(hash((headline, published_date, published_time))) % 10**9}"
    cur = conn.execute(
        """INSERT INTO articles
           (ticker, url, url_norm, headline, headline_hash, source, published_date,
            published_time, discovered_at, status, attempts)
           VALUES (?, ?, ?, ?, ?, 'Reuters', ?, ?, ?, 'pending', 0)""",
        (ticker, url, url, headline, "h" + url, published_date, published_time,
         util.iso(util.utcnow())),
    )
    conn.commit()
    return cur.lastrowid


def seed_scored(conn, rows, model_key="cardiffnlp"):
    """rows: (headline, label, confidence, published_date, published_time, ticker)"""
    for headline, label, conf, pdate, ptime, ticker in rows:
        seed_article(conn, headline, ticker=ticker, published_date=pdate, published_time=ptime)
    clean.build_clean_articles(conn)
    clean_rows = conn.execute("SELECT id, headline_clean FROM clean_articles").fetchall()
    model = sentiment.model_tag(model_key)
    for (headline, label, conf, *_), crow in zip(rows, clean_rows):
        assert crow["headline_clean"] == clean.clean_text(headline)
        conn.execute(
            "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at) VALUES (?,?,?,?,?)",
            (crow["id"], model, label, conf, util.iso(util.utcnow())),
        )
    conn.commit()


class TempDbTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "sentiment.db")
        self.conn = db.get_conn(self.db_path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()


ROWS = [
    ("SLGL shares surge on approval", "positive", 0.97, "2026-12-03", "09:30AM", "slgl"),
    ("SLGL rally continues", "positive", 0.80, "2026-12-03", "11:00AM", "slgl"),
    ("SLGL drops on weak data", "negative", 0.91, "2026-12-04", "08:00AM", "slgl"),
    ("Analysts neutral on SLGL", "neutral", 0.66, "2026-12-04", "10:00AM", "slgl"),
]


class TestCompute(TempDbTestCase):
    def setUp(self):
        super().setUp()
        seed_scored(self.conn, ROWS)
        self.conn.execute(
            """INSERT INTO fundamentals (ticker, scraped_at, current_price, target_price, analyst_rating, raw_json)
               VALUES ('SLGL', ?, 10.0, 15.0, 'Buy', '{}')""",
            (util.iso(util.utcnow()),),
        )
        self.conn.commit()

    def test_breakdown_pct_and_confidence(self):
        rep = report.compute_report(self.conn, "SLGL", sentiment.model_tag("cardiffnlp"))
        bd = rep["breakdown"]
        self.assertEqual(bd["total"], 4)
        self.assertEqual(bd["counts"], {"negative": 1, "neutral": 1, "positive": 2})
        self.assertEqual(bd["pct"]["positive"], 50.0)
        self.assertAlmostEqual(bd["mean_confidence"], (0.97 + 0.80 + 0.91 + 0.66) / 4)

    def test_daily_uses_utc_date_and_label_score(self):
        rep = report.compute_report(self.conn, "SLGL", sentiment.model_tag("cardiffnlp"))
        self.assertEqual(set(rep["daily"]), {"2026-12-03", "2026-12-04"})
        self.assertAlmostEqual(rep["daily"]["2026-12-03"], (1.0 + 1.0) / 2)
        self.assertAlmostEqual(rep["daily"]["2026-12-04"], (-1.0 + 0.0) / 2)

    def test_fundamentals_split(self):
        rep = report.compute_report(self.conn, "SLGL", sentiment.model_tag("cardiffnlp"))
        fund = rep["fundamentals"]
        self.assertEqual(fund["analyst_rating"], "Buy")
        self.assertEqual(fund["price_view"], "upside")
        self.assertEqual(fund["by_rating"]["Buy"]["positive"], 2)

    def test_missing_fundamentals_skips_section(self):
        rep = report.compute_report(self.conn, "MSFT", sentiment.model_tag("cardiffnlp"))
        self.assertIsNone(rep["fundamentals"])
        self.assertEqual(rep["breakdown"]["total"], 0)

    def test_top_headlines_sorted_by_confidence(self):
        rep = report.compute_report(self.conn, "SLGL", sentiment.model_tag("cardiffnlp"))
        self.assertEqual(rep["top"]["positive"][0]["headline"], "SLGL shares surge on approval")
        self.assertEqual(len(rep["top"]["positive"]), 2)

    def test_markdown_contains_all_sections_and_bias_note(self):
        rep = report.compute_report(self.conn, "SLGL", sentiment.model_tag("cardiffnlp"))
        md = report.render_markdown(rep, "2026-12-04")
        for needle in ("# SLGL sentiment report", "Sentiment breakdown", "Sentiment over time",
                       "Sentiment vs fundamentals", "Top positive headlines", "Bias note",
                       "cardiffnlp@3216a57", "press releases"):
            self.assertIn(needle, md)

    def test_label_score_mapping(self):
        self.assertEqual(report.LABEL_SCORE, {"positive": 1.0, "neutral": 0.0, "negative": -1.0})

    def test_resolve_model(self):
        self.assertEqual(report.resolve_model("cardiffnlp"), "cardiffnlp@3216a57")
        self.assertEqual(report.resolve_model("custom@abc1234"), "custom@abc1234")


class TestMarkdownEscaping(TempDbTestCase):
    def test_escapes_pipes_and_newlines_in_headline_cells(self):
        seed_scored(self.conn, [
            ("SLGL | merger | talks advance", "positive", 0.95, "2026-12-03", "09:30AM", "slgl"),
        ])
        rep = report.compute_report(self.conn, "SLGL", sentiment.model_tag("cardiffnlp"))
        md = report.render_markdown(rep, "2026-12-04")
        self.assertIn("SLGL \\| merger \\| talks advance", md)
        self.assertNotIn("| SLGL | merger |", md)


class TestCli(TempDbTestCase):
    def test_main_writes_markdown_report(self):
        seed_scored(self.conn, ROWS)
        self.conn.close()
        out = os.path.join(self.tmp.name, "reports")
        rc = report.main(["--db", self.db_path, "--ticker", "slgl", "--out", out])
        self.assertEqual(rc, 0)
        files = os.listdir(out)
        self.assertTrue(any(f.startswith("SLGL_") and f.endswith(".md") for f in files))

    def test_main_empty_ticker_returns_nonzero(self):
        self.conn.close()
        rc = report.main(["--db", self.db_path, "--ticker", "ZZZZ", "--out", self.tmp.name])
        self.assertEqual(rc, 1)

    def test_watchlist_returns_zero_when_some_tickers_have_scores(self):
        seed_scored(self.conn, [
            ("SLGL shares surge", "positive", 0.9, "2026-12-03", "09:30AM", "slgl"),
        ])
        self.conn.close()
        rc = report.main(["--db", self.db_path, "--watchlist", "--out", self.tmp.name])
        self.assertEqual(rc, 0)

    def test_watchlist_returns_nonzero_when_all_tickers_empty(self):
        self.conn.close()
        rc = report.main(["--db", self.db_path, "--watchlist", "--out", self.tmp.name])
        self.assertEqual(rc, 1)


class TestHireTriggerCpuBudget(TempDbTestCase):
    def test_budget_constant_is_named(self):
        self.assertEqual(report.HIRE_TRIGGER_REPORT_CPU_BUDGET_S, 60.0)

    def test_warns_when_cpu_budget_exceeded(self):
        import io
        from contextlib import redirect_stdout
        from unittest import mock
        seed_scored(self.conn, [
            ("SLGL shares surge", "positive", 0.9, "2026-12-03", "09:30AM", "slgl"),
        ])
        self.conn.close()
        with mock.patch("report.time") as mt:
            mt.perf_counter.side_effect = [0.0, 120.0]
            buf = io.StringIO()
            with redirect_stdout(buf):
                report.main(["--db", self.db_path, "--ticker", "slgl", "--out", self.tmp.name])
        out = buf.getvalue()
        self.assertIn("HIRE TRIGGER", out)
        self.assertIn("REPORT_CPU_BUDGET_S=60", out)

    def test_no_warning_under_budget(self):
        import io
        from contextlib import redirect_stdout
        seed_scored(self.conn, [
            ("SLGL shares surge", "positive", 0.9, "2026-12-03", "09:30AM", "slgl"),
        ])
        self.conn.close()
        buf = io.StringIO()
        with redirect_stdout(buf):
            report.main(["--db", self.db_path, "--ticker", "slgl", "--out", self.tmp.name])
        self.assertNotIn("HIRE TRIGGER", buf.getvalue())


if __name__ == "__main__":
    unittest.main()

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
from dashboard import queries


def seed_article(conn, headline, *, ticker="SLGL", pdate="2026-12-03", ptime="09:30AM", status="pending"):
    url = f"https://example.com/{abs(hash((headline, ticker, pdate, ptime))) % 10**9}"
    cur = conn.execute(
        """INSERT INTO articles (ticker, url, url_norm, headline, headline_hash, source,
           published_date, published_time, discovered_at, status, attempts)
           VALUES (?, ?, ?, ?, ?, 'Reuters', ?, ?, ?, ?, 0)""",
        (ticker, url, url, headline, "h" + url, pdate, ptime, util.iso(util.utcnow()), status),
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

    def seed_scored(self, rows):
        for headline, label, conf, ticker in rows:
            seed_article(self.conn, headline, ticker=ticker)
        clean.build_clean_articles(self.conn)
        clean_rows = self.conn.execute("SELECT id FROM clean_articles ORDER BY id").fetchall()
        for (headline, label, conf, ticker), crow in zip(rows, clean_rows):
            for key in ("cardiffnlp", "distilbert"):
                self.conn.execute(
                    "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at, text_source) VALUES (?,?,?,?,?,?)",
                    (crow["id"], sentiment.model_tag(key), label, conf, util.iso(util.utcnow()), "headline"),
                )
        self.conn.commit()


ROWS = [
    ("SLGL shares surge on approval", "positive", 0.97, "SLGL"),
    ("SLGL drops on weak data", "negative", 0.91, "SLGL"),
    ("AAPL steady update", "neutral", 0.66, "AAPL"),
]


class TestQueries(TempDbTestCase):
    def setUp(self):
        super().setUp()
        self.seed_scored(ROWS)
        db.record_scrape_run(self.conn, "SLGL", util.iso(util.utcnow()))
        self.conn.execute(
            "INSERT INTO fundamentals (ticker, scraped_at, current_price, target_price, analyst_rating, raw_json) VALUES ('SLGL', ?, 10.0, 15.0, 'Buy', '{}')",
            (util.iso(util.utcnow()),),
        )
        self.conn.commit()

    def test_tickers_and_models(self):
        self.assertEqual(queries.tickers(self.conn), ["AAPL", "SLGL"])
        self.assertEqual(queries.models(self.conn), ["cardiffnlp@3216a57", "distilbert@714eb0f"])

    def test_scrape_health(self):
        health = queries.scrape_health(self.conn)
        slgl = next(h for h in health if h["ticker"] == "SLGL")
        self.assertEqual(slgl["pending"], 2)
        self.assertEqual(slgl["total"], 2)
        self.assertTrue(slgl["last_finviz_fetch"])

    def test_list_articles_filter(self):
        self.assertEqual(len(queries.list_articles(self.conn)), 3)
        self.assertEqual(len(queries.list_articles(self.conn, ticker="slgl")), 2)
        self.assertEqual(len(queries.list_articles(self.conn, status="pending")), 3)
        self.assertEqual(len(queries.list_articles(self.conn, ticker="aapl", status="pending")), 1)

    def test_article_detail_full_content(self):
        aid = seed_article(self.conn, "Full body article headline", status="success")
        self.conn.execute("UPDATE articles SET content=? WHERE id=?",
                          ("The complete article body text. " * 50, aid))
        self.conn.commit()
        d = queries.article_detail(self.conn, aid)
        self.assertEqual(d["id"], aid)
        self.assertIn("complete article body", d["content"])
        self.assertGreater(d["content_chars"], 500)
        self.assertIsNone(queries.article_detail(self.conn, 99999))

    def test_list_rejected_includes_blocked_fetches(self):
        self.conn.execute(
            "UPDATE articles SET status='blocked', last_error='HTTP 403: Forbidden' WHERE id=1")
        db.mark_content_bad(self.conn, 2, 1, "paywall:subscribe now", util.iso(util.utcnow()), 200, "excerpt")
        self.conn.commit()
        rows = queries.list_rejected(self.conn)
        kinds = {r["kind"] for r in rows}
        self.assertEqual(kinds, {"content", "fetch"})
        fetch_row = next(r for r in rows if r["kind"] == "fetch")
        self.assertIn("403", fetch_row["reason"])
        content_row = next(r for r in rows if r["kind"] == "content")
        self.assertIn("paywall", content_row["reason"])

    def test_list_fundamentals_and_clean(self):
        self.assertEqual(len(queries.list_fundamentals(self.conn, ticker="slgl")), 1)
        self.assertEqual(len(queries.list_clean_articles(self.conn, ticker="SLGL")), 2)
        self.assertEqual(len(queries.list_clean_runs(self.conn)), 1)

    def test_list_scores_filter(self):
        self.assertEqual(len(queries.list_scores(self.conn)), 6)
        self.assertEqual(len(queries.list_scores(self.conn, ticker="slgl", model="cardiffnlp@3216a57")), 2)

    def test_coverage(self):
        cov = {c["model"]: c for c in queries.coverage(self.conn)}
        self.assertEqual(cov["cardiffnlp@3216a57"]["scored"], 3)
        self.assertEqual(cov["cardiffnlp@3216a57"]["missing"], 0)

    def test_label_distribution(self):
        bd = queries.label_distribution(self.conn, "SLGL", "cardiffnlp@3216a57")
        self.assertEqual(bd["total"], 2)
        self.assertEqual(bd["counts"], {"negative": 1, "neutral": 0, "positive": 1})

    def test_disagreements(self):
        rows = queries.disagreements(self.conn, ticker="SLGL")
        self.assertTrue(all(r["ticker"] == "SLGL" for r in rows))

    def test_correctness_checks_all_ok_on_clean_db(self):
        checks = queries.correctness_checks(self.conn)
        self.assertTrue(all(c["ok"] for c in checks), [c for c in checks if not c["ok"]])

    def test_correctness_checks_flag_bad_label_and_mixed_source(self):
        rows = self.conn.execute("SELECT id FROM clean_articles ORDER BY id LIMIT 2").fetchall()
        for crow, ts in zip(rows, ["headline", "content_first"]):
            self.conn.execute(
                "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at, text_source) VALUES (?,?,?,?,?,?)",
                (crow["id"], "rogue@deadbee", "ecstatic", 0.5, util.iso(util.utcnow()), ts),
            )
        self.conn.commit()
        checks = {c["check"]: c for c in queries.correctness_checks(self.conn)}
        self.assertFalse(checks["labels canonical"]["ok"])
        self.assertFalse(checks["model tags pinned"]["ok"])
        ts_checks = [c for c in checks.values() if c["check"].startswith("single TEXT_SOURCE")]
        self.assertFalse(all(c["ok"] for c in ts_checks))

    def test_list_reports(self):
        self.assertEqual(queries.list_reports(os.path.join(self.tmp.name, "nope")), [])
        rdir = os.path.join(self.tmp.name, "reports")
        os.mkdir(rdir)
        Path(rdir, "a.md").write_text("x")
        Path(rdir, "b.png").write_bytes(b"x")
        names = [f["name"] for f in queries.list_reports(rdir)]
        self.assertEqual(names, ["a.md", "b.png"])


if __name__ == "__main__":
    unittest.main()

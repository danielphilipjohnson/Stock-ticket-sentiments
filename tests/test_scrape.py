import os
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import db
import finviz
import scrape
import textutil
import util

FIXTURE_HTML = """
<html><body>
<table class="snapshot-table2">
  <tr><td>Price</td><td>$12.34</td><td>Target Price</td><td>$20.00</td></tr>
  <tr><td>P/E</td><td>-</td><td>EPS (ttm)</td><td>-0.50</td></tr>
</table>
<div class="fullview-ratings-outer">Buy</div>
<table id="news-table">
  <tr><td>Dec-03-26</td><td></td></tr>
  <tr><td>09:30AM</td><td><a href="https://example.com/a1?utm_source=finviz&amp;id=1">First headline about markets</a> (Reuters)</td></tr>
  <tr><td>10:15AM</td><td><a href="https://example.com/a2">Second headline here</a> (Bloomberg)</td></tr>
  <tr><td>Dec-04-26</td></tr>
  <tr><td>08:00AM</td><td><a href="https://news.site.example/a3#fragment">Third headline today</a> (AP)</td></tr>
</table>
</body></html>
"""

GOOD_ARTICLE_HTML = (
    "<html><body><article><p>" + ("The company reported strong quarterly results and said "
    "that it expects growth to continue through the next fiscal year. " * 12) + "</p></article></body></html>"
)
PAYWALL_ARTICLE_HTML = (
    "<html><body><article><p>" + ("Subscribe now to read the full story. " * 40) + "</p></article></body></html>"
)
SHORT_ARTICLE_HTML = "<html><body><p>Too short.</p></body></html>"
NON_ENGLISH_ARTICLE_HTML = (
    "<html><body><p>" + ("Der Markt ist heute stark gefallen und die Anleger sind nervös. " * 20) + "</p></body></html>"
)


def fake_finviz_fetcher(html=FIXTURE_HTML):
    def fetch(url, timeout=finviz.REQUEST_TIMEOUT):
        assert "finviz.com/quote.ashx" in url
        return 200, html
    return fetch


class TempDbTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "sentiment.db")
        self.conn = db.get_conn(self.db_path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()


class TestNormalization(unittest.TestCase):
    def test_normalize_url_strips_tracking_and_fragment(self):
        url = "HTTPS://Example.COM/a1?utm_source=finviz&id=1&fbclid=xyz#frag"
        self.assertEqual(textutil.normalize_url(url), "https://example.com/a1?id=1")

    def test_normalize_url_strips_trailing_slash(self):
        self.assertEqual(textutil.normalize_url("https://example.com/a2/"), "https://example.com/a2")

    def test_headline_hash_case_and_whitespace_insensitive(self):
        self.assertEqual(
            textutil.headline_hash("  Hello   World "),
            textutil.headline_hash("hello world"),
        )

    def test_simhash_hamming(self):
        a = "the quick brown fox jumps over the lazy dog near the river bank today"
        b = "the quick brown fox jumps over the lazy dog near the river bank tomorrow"
        c = "completely different text about quantum physics and astronomy research"
        self.assertLessEqual(textutil.hamming(textutil.simhash(a), textutil.simhash(b)), 10)
        self.assertGreater(textutil.hamming(textutil.simhash(a), textutil.simhash(c)), 10)


class TestParsers(unittest.TestCase):
    def test_parse_news_table(self):
        rows = finviz.parse_news_table(FIXTURE_HTML)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["published_date"], "2026-12-03")
        self.assertEqual(rows[0]["published_time"], "09:30AM")
        self.assertEqual(rows[0]["headline"], "First headline about markets")
        self.assertEqual(rows[0]["source"], "Reuters")
        self.assertEqual(rows[0]["url"], "https://example.com/a1?utm_source=finviz&id=1")
        self.assertEqual(rows[2]["published_date"], "2026-12-04")
        self.assertEqual(rows[2]["source"], "AP")

    def test_parse_fundamentals(self):
        fund = finviz.parse_fundamentals(FIXTURE_HTML)
        self.assertEqual(fund["current_price"], 12.34)
        self.assertEqual(fund["target_price"], 20.00)
        self.assertEqual(fund["analyst_rating"], "Buy")

    def test_extract_text_skips_nav_ads_and_asides(self):
        html = """
        <html><body>
        <div class="top-nav markets-bar">U.S. markets open in 48m S&amp;P Futures 7,239.50</div>
        <div class="advertisement">ADVERTISEMENT paid press release</div>
        <aside class="sidebar">Related tickers</aside>
        <nav>Europe Markets Asia Markets</nav>
        <article><p>The real article body text here.</p></article>
        </body></html>
        """
        text = textutil.extract_text(html)
        self.assertIn("The real article body text here.", text)
        self.assertNotIn("markets open", text)
        self.assertNotIn("ADVERTISEMENT", text)
        self.assertNotIn("Related tickers", text)
        self.assertNotIn("Europe Markets", text)

    def test_extract_text_prefers_main_tag(self):
        html = """
        <html><body>
        <div class="top-nav">U.S. markets open in 48m</div>
        <main>
          <h1>Sol-Gel Reports Full-Year 2022 Results</h1>
          <p>The real article body text here.</p>
        </main>
        <footer>Copyright 2026</footer>
        </body></html>
        """
        text = textutil.extract_text(html)
        self.assertIn("Sol-Gel Reports Full-Year 2022 Results", text)
        self.assertIn("The real article body text here.", text)
        self.assertNotIn("markets open", text)
        self.assertNotIn("Copyright", text)

    def test_extract_text_falls_back_without_main_tag(self):
        html = "<html><body><p>Only body content, no main tag.</p></body></html>"
        self.assertIn("Only body content, no main tag.", textutil.extract_text(html))


class TestPhaseA(TempDbTestCase):
    def test_ingest_inserts_and_records_run(self):
        result = scrape.ingest_ticker(self.conn, "slgl", fetcher=fake_finviz_fetcher())
        self.assertFalse(result["skipped"])
        self.assertEqual(result["new_articles"], 3)
        rows = self.conn.execute("SELECT * FROM articles ORDER BY id").fetchall()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["status"] == "pending" for r in rows))
        self.assertEqual(rows[0]["ticker"], "SLGL")
        self.assertEqual(rows[0]["url_norm"], "https://example.com/a1?id=1")
        runs = self.conn.execute("SELECT * FROM scrape_runs").fetchall()
        self.assertEqual(len(runs), 1)
        fund = self.conn.execute("SELECT * FROM fundamentals").fetchall()
        self.assertEqual(len(fund), 1)
        self.assertEqual(fund[0]["analyst_rating"], "Buy")

    def test_cooldown_skips_and_force_rededupes(self):
        scrape.ingest_ticker(self.conn, "SLGL", fetcher=fake_finviz_fetcher())
        skipped = scrape.ingest_ticker(self.conn, "SLGL", fetcher=fake_finviz_fetcher())
        self.assertTrue(skipped["skipped"])
        forced = scrape.ingest_ticker(self.conn, "SLGL", force=True, fetcher=fake_finviz_fetcher())
        self.assertFalse(forced["skipped"])
        self.assertEqual(forced["new_articles"], 0)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) n FROM articles").fetchone()["n"], 3)

    def test_within_cooldown(self):
        self.assertFalse(db.within_cooldown(self.conn, "SLGL", 6))
        scrape.ingest_ticker(self.conn, "SLGL", fetcher=fake_finviz_fetcher())
        self.assertTrue(db.within_cooldown(self.conn, "SLGL", 6))
        self.conn.execute(
            "UPDATE scrape_runs SET fetched_at=? WHERE ticker='SLGL'",
            (util.iso(datetime.now(UTC) - timedelta(hours=7)),),
        )
        self.conn.commit()
        self.assertFalse(db.within_cooldown(self.conn, "SLGL", 6))


class TestPhaseB(TempDbTestCase):
    def _seed_article(self, url="https://example.com/a1?id=1"):
        scrape.ingest_ticker(self.conn, "SLGL", fetcher=fake_finviz_fetcher())
        self.conn.execute("DELETE FROM articles WHERE id != 1")
        self.conn.execute(
            "UPDATE articles SET url=?, url_norm=? WHERE id=1",
            (url, textutil.normalize_url(url)),
        )
        self.conn.commit()

    def test_good_content_success(self):
        self._seed_article()
        results = scrape.fetch_pending_content(
            self.conn, limit=1, sleep_per_domain=0,
            fetcher=lambda url, timeout=0: (200, GOOD_ARTICLE_HTML),
        )
        self.assertEqual(results["success"], 1)
        row = self.conn.execute("SELECT * FROM articles WHERE id=1").fetchone()
        self.assertEqual(row["status"], "success")
        self.assertIsNotNone(row["content"])
        self.assertIsNotNone(row["content_hash"])
        self.assertIsNotNone(row["content_scraped_at"])

    def test_paywall_marked_bad_with_bad_content_row(self):
        self._seed_article()
        results = scrape.fetch_pending_content(
            self.conn, limit=1, sleep_per_domain=0,
            fetcher=lambda url, timeout=0: (200, PAYWALL_ARTICLE_HTML),
        )
        self.assertEqual(results["bad"], 1)
        row = self.conn.execute("SELECT * FROM articles WHERE id=1").fetchone()
        self.assertEqual(row["status"], "bad")
        bad = self.conn.execute("SELECT * FROM bad_content WHERE article_id=1").fetchall()
        self.assertEqual(len(bad), 1)
        self.assertTrue(bad[0]["reason"].startswith("paywall:"))
        self.assertEqual(bad[0]["http_status"], 200)

    def test_short_and_non_english_bad(self):
        for html, reason_prefix in ((SHORT_ARTICLE_HTML, "too_short"), (NON_ENGLISH_ARTICLE_HTML, "non_english")):
            with self.subTest(reason=reason_prefix):
                conn = db.get_conn(self.db_path + f".{reason_prefix}")
                scrape.ingest_ticker(conn, "SLGL", fetcher=fake_finviz_fetcher())
                conn.execute("DELETE FROM articles WHERE id != 1")
                conn.commit()
                results = scrape.fetch_pending_content(
                    conn, limit=1, sleep_per_domain=0,
                    fetcher=lambda url, timeout=0, h=html: (200, h),
                )
                self.assertEqual(results["bad"], 1)
                row = conn.execute("SELECT * FROM articles WHERE id=1").fetchone()
                self.assertEqual(row["status"], "bad")
                self.assertTrue(row["last_error"].startswith(reason_prefix))
                conn.close()

    def test_duplicate_content_bad(self):
        self._seed_article()
        scrape.fetch_pending_content(
            self.conn, limit=1, sleep_per_domain=0,
            fetcher=lambda url, timeout=0: (200, GOOD_ARTICLE_HTML),
        )
        self.conn.execute(
            "INSERT INTO articles (ticker, url, url_norm, headline, headline_hash, source,"
            " published_date, published_time, discovered_at, status, attempts)"
            " VALUES ('SLGL','https://example.com/a9','https://example.com/a9','Other headline',"
            " 'x','AP','2026-12-04','09:00AM',?, 'pending', 0)",
            (util.iso(util.utcnow()),),
        )
        self.conn.commit()
        results = scrape.fetch_pending_content(
            self.conn, limit=1, sleep_per_domain=0,
            fetcher=lambda url, timeout=0: (200, GOOD_ARTICLE_HTML),
        )
        self.assertEqual(results["bad"], 1)
        row = self.conn.execute("SELECT * FROM articles WHERE url_norm='https://example.com/a9'").fetchone()
        self.assertEqual(row["status"], "bad")
        self.assertEqual(row["last_error"], "duplicate")

    def test_blocked_status_and_retry_backoff(self):
        self._seed_article()
        results = scrape.fetch_pending_content(
            self.conn, limit=1, sleep_per_domain=0,
            fetcher=lambda url, timeout=0: (_ for _ in ()).throw(finviz.FetchError(status=403, message="Forbidden")),
        )
        self.assertEqual(results["blocked"], 1)
        row = self.conn.execute("SELECT * FROM articles WHERE id=1").fetchone()
        self.assertEqual(row["status"], "blocked")
        self.assertEqual(row["attempts"], 1)
        self.assertIsNotNone(row["next_retry_at"])

        results = scrape.fetch_pending_content(
            self.conn, limit=1, sleep_per_domain=0,
            fetcher=lambda url, timeout=0: (_ for _ in ()).throw(finviz.FetchError(status=500, message="Server Error")),
        )
        self.assertEqual(results["retry"], 0)
        row = self.conn.execute("SELECT * FROM articles WHERE id=1").fetchone()
        self.assertEqual(row["status"], "blocked")

        self.conn.execute("UPDATE articles SET status='pending', next_retry_at=NULL, attempts=0 WHERE id=1")
        self.conn.commit()
        results = scrape.fetch_pending_content(
            self.conn, limit=1, sleep_per_domain=0,
            fetcher=lambda url, timeout=0: (_ for _ in ()).throw(finviz.FetchError(status=500, message="Server Error")),
        )
        self.assertEqual(results["retry"], 1)
        row = self.conn.execute("SELECT * FROM articles WHERE id=1").fetchone()
        self.assertEqual(row["status"], "pending")
        self.assertEqual(row["attempts"], 1)

    def test_same_pass_duplicate_detected(self):
        self._seed_article()
        self.conn.execute(
            "INSERT INTO articles (ticker, url, url_norm, headline, headline_hash, source,"
            " published_date, published_time, discovered_at, status, attempts)"
            " VALUES ('SLGL','https://example.com/a9','https://example.com/a9','Other headline',"
            " 'y','AP','2026-12-04','09:00AM',?, 'pending', 0)",
            (util.iso(util.utcnow()),),
        )
        self.conn.commit()
        results = scrape.fetch_pending_content(
            self.conn, limit=2, sleep_per_domain=0,
            fetcher=lambda url, timeout=0: (200, GOOD_ARTICLE_HTML),
        )
        self.assertEqual(results["success"], 1)
        self.assertEqual(results["bad"], 1)
        row = self.conn.execute("SELECT * FROM articles WHERE id=1").fetchone()
        self.assertEqual(row["status"], "bad")
        self.assertEqual(row["last_error"], "duplicate")

    def test_pending_selection_respects_next_retry(self):
        self._seed_article()
        future = util.iso(util.utcnow() + timedelta(hours=2))
        self.conn.execute("UPDATE articles SET next_retry_at=? WHERE id=1", (future,))
        self.conn.commit()
        rows = self.conn.execute(
            "SELECT id FROM articles WHERE status='pending' AND content IS NULL"
            " AND (next_retry_at IS NULL OR next_retry_at <= ?)",
            (util.iso(util.utcnow()),),
        ).fetchall()
        self.assertEqual(rows, [])


class TestCli(TempDbTestCase):
    def test_status_command(self):
        scrape.ingest_ticker(self.conn, "SLGL", fetcher=fake_finviz_fetcher())
        self.conn.close()
        rc = scrape.main(["--db", self.db_path, "status"])
        self.assertEqual(rc, 0)

    def test_ingest_continues_after_failed_ticker(self):
        from unittest import mock
        calls = []

        def fake_ingest(conn, ticker, **kwargs):
            calls.append(ticker)
            if ticker == "BAD":
                raise finviz.FetchError(status=403, message="Forbidden")
            return {"ticker": ticker, "skipped": False, "new_articles": 3, "total_news": 3}

        with mock.patch("scrape.ingest_ticker", side_effect=fake_ingest):
            rc = scrape.main(["--db", self.db_path, "ingest", "BAD", "SLGL"])
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["BAD", "SLGL"])


class TestPoliteDelay(unittest.TestCase):
    def test_delay_within_bounds(self):
        for _ in range(200):
            d = scrape.polite_delay()
            self.assertGreaterEqual(d, scrape.POLITE_SLEEP_MIN_S)
            self.assertLessEqual(d, scrape.POLITE_SLEEP_MAX_S)
        self.assertEqual(scrape.POLITE_SLEEP_MIN_S, 1.0)
        self.assertEqual(scrape.POLITE_SLEEP_MAX_S, 50.0)

    def test_seeded_rng_is_deterministic(self):
        import random
        a = [scrape.polite_delay(random.Random(42)) for _ in range(5)]
        b = [scrape.polite_delay(random.Random(42)) for _ in range(5)]
        self.assertEqual(a, b)

    def test_fetch_pending_content_draws_random_delay_when_unset(self):
        import os
        import tempfile
        from unittest import mock
        tmp = tempfile.TemporaryDirectory()
        conn = db.get_conn(os.path.join(tmp.name, "t.db"))
        conn.execute(
            """INSERT INTO articles (ticker, url, url_norm, headline, headline_hash,
                 discovered_at, status) VALUES ('SLGL','https://a.example/1','https://a.example/1','h','h','now','pending')"""
        )
        conn.commit()
        with mock.patch("scrape.polite_delay", return_value=7.5) as pd, \
             mock.patch("scrape.time.sleep") as slp, \
             mock.patch("scrape.time.monotonic", side_effect=[0.0, 0.0, 1.0]), \
             mock.patch("scrape.finviz.http_get", return_value=(200, "x")):
            scrape.fetch_pending_content(conn, limit=1, fetcher=lambda url: (200, SHORT_ARTICLE_HTML))
        pd.assert_called_once()
        slp.assert_called_once_with(7.5)
        conn.close()
        tmp.cleanup()

    def test_cmd_watchlist_uses_polite_delay_between_tickers(self):
        from unittest import mock
        delays = []
        with mock.patch("scrape.ingest_ticker") as it, \
             mock.patch("scrape.fetch_pending_content", return_value={"success": 0, "bad": 0, "blocked": 0, "retry": 0}), \
             mock.patch("scrape.polite_delay", side_effect=lambda: delays.append(1) or 3.0), \
             mock.patch("db.get_conn"):
            it.return_value = {"ticker": "X", "skipped": False, "new_articles": 0, "total_news": 0}
            args = type("A", (), {"db": ":memory:", "force": False, "limit": 1})()
            scrape.cmd_watchlist(args)
        self.assertEqual(len(delays), len(scrape.DEFAULT_WATCHLIST) - 1)


class TestHireTriggerWatchlist(unittest.TestCase):
    def test_constant_is_named_and_equals_10(self):
        self.assertEqual(scrape.HIRE_TRIGGER_MAX_SESSION_TICKERS, 10)
        self.assertEqual(len(scrape.DEFAULT_WATCHLIST), 10)

    def test_no_warning_at_or_below_limit(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            scrape.warn_if_hire_trigger_watchlist(scrape.DEFAULT_WATCHLIST)
        self.assertNotIn("HIRE TRIGGER", buf.getvalue())

    def test_warns_above_limit(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        tickers = [f"T{i}" for i in range(scrape.HIRE_TRIGGER_MAX_SESSION_TICKERS + 1)]
        with redirect_stdout(buf):
            scrape.warn_if_hire_trigger_watchlist(tickers)
        out = buf.getvalue()
        self.assertIn("HIRE TRIGGER", out)
        self.assertIn("11 tickers", out)
        self.assertIn("MAX_SESSION_TICKERS=10", out)


if __name__ == "__main__":
    unittest.main()

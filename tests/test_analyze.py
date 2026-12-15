import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import analyze
import clean
import db
import report
import scrape
import sentiment
import util


class TempDbTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "sentiment.db")
        self.conn = db.get_conn(self.db_path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()


class TestStageArgv(unittest.TestCase):
    def args(self, **kw):
        defaults = {"db": "/tmp/x.db", "ticker": "SLGL", "watchlist": False, "force": False,
                        "limit": 20, "model": "cardiffnlp", "stages": None}
        defaults.update(kw)
        return argparse_ns(defaults)

    def test_full_chain_argv(self):
        a = self.args()
        self.assertEqual(analyze.stage_argv("ingest", a, ["SLGL"]),
                         ["--db", "/tmp/x.db", "ingest", "SLGL"])
        self.assertEqual(analyze.stage_argv("content", a, ["SLGL"]),
                         ["--db", "/tmp/x.db", "content", "--limit", "20"])
        self.assertEqual(analyze.stage_argv("clean", a, ["SLGL"]), ["--db", "/tmp/x.db"])
        self.assertEqual(analyze.stage_argv("score", a, ["SLGL"]),
                         ["--db", "/tmp/x.db", "--model", "cardiffnlp", "--ticker", "SLGL"])
        self.assertEqual(analyze.stage_argv("report", a, ["SLGL"]),
                         ["--db", "/tmp/x.db", "--model", "cardiffnlp", "--ticker", "SLGL"])

    def test_force_and_watchlist(self):
        a = self.args(force=True, watchlist=True, ticker=None)
        self.assertIn("--force", analyze.stage_argv("ingest", a, ["AAPL", "MSFT"]))
        self.assertIn("--watchlist", analyze.stage_argv("report", a, ["AAPL"]))
        score_argv = analyze.stage_argv("score", a, ["AAPL"])
        self.assertNotIn("--ticker", score_argv)


def argparse_ns(d):
    import argparse
    return argparse.Namespace(**d)


class TestRun(TempDbTestCase):
    def test_stages_run_in_fixed_order(self):
        calls = []

        def fake_main(module_name):
            def _main(argv):
                calls.append((module_name, argv))
                return 0
            return _main

        with mock.patch.object(scrape, "main", fake_main("scrape")), \
             mock.patch.object(clean, "main", fake_main("clean")), \
             mock.patch.object(sentiment, "main", fake_main("sentiment")), \
             mock.patch.object(report, "main", fake_main("report")):
            rc = analyze.main(["--db", self.db_path, "slgl"])
        self.assertEqual(rc, 0)
        self.assertEqual([c[0] for c in calls], ["scrape", "scrape", "clean", "sentiment", "report"])
        self.assertEqual(calls[0][1][-1], "SLGL")

    def test_stages_subset(self):
        calls = []
        with mock.patch.object(clean, "main", lambda argv: calls.append("clean") or 0), \
             mock.patch.object(sentiment, "main", lambda argv: calls.append("sentiment") or 0):
            rc = analyze.main(["--db", self.db_path, "SLGL", "--stages", "clean,score"])
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["clean", "sentiment"])

    def test_fail_fast_stops_chain(self):
        calls = []
        with mock.patch.object(scrape, "main", lambda argv: calls.append(argv[2]) or 0), \
             mock.patch.object(clean, "main", lambda argv: calls.append("clean") or 1), \
             mock.patch.object(sentiment, "main", lambda argv: calls.append("sentiment") or 0):
            rc = analyze.main(["--db", self.db_path, "SLGL"])
        self.assertEqual(rc, 1)
        self.assertEqual(calls, ["ingest", "content", "clean"])

    def test_unknown_stage_rejected(self):
        rc = analyze.main(["--db", self.db_path, "SLGL", "--stages", "clean,bogus"])
        self.assertEqual(rc, 2)

    def test_missing_ticker_rejected(self):
        rc = analyze.main(["--db", self.db_path])
        self.assertEqual(rc, 2)


class TestStatus(TempDbTestCase):
    def test_status_counts(self):
        self.conn.execute(
            """INSERT INTO articles
               (ticker, url, url_norm, headline, headline_hash, source, published_date,
                published_time, discovered_at, status, attempts)
               VALUES ('SLGL','https://x.com/1','https://x.com/1','Headline one here','h1','R',
                       '2026-12-03','09:30AM',?, 'pending', 0)""",
            (util.iso(util.utcnow()),),
        )
        self.conn.execute(
            """INSERT INTO articles
               (ticker, url, url_norm, headline, headline_hash, source, published_date,
                published_time, discovered_at, status, attempts)
               VALUES ('SLGL','https://x.com/2','https://x.com/2','Headline two here','h2','R',
                       '2026-12-03','09:31AM',?, 'success', 1)""",
            (util.iso(util.utcnow()),),
        )
        clean.build_clean_articles(self.conn)
        self.conn.commit()
        self.conn.close()
        rc = analyze.main(["--db", self.db_path, "status"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

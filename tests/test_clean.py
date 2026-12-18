import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import clean
import db
import util

_seed_counter = [0]


def seed_article(conn, headline, *, ticker="slgl", url=None,
                 source=" Reuters ", published_date="2026-12-03", published_time="09:30AM",
                 status="pending", content=None):
    if url is None:
        _seed_counter[0] += 1
        url = f"https://example.com/a{_seed_counter[0]}"
    cur = conn.execute(
        """INSERT INTO articles
           (ticker, url, url_norm, headline, headline_hash, source, published_date,
            published_time, discovered_at, content, status, attempts)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)""",
        (ticker, url, url, headline, "h" + url, source, published_date,
         published_time, util.iso(util.utcnow()), content, status),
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


class TestCleanText(unittest.TestCase):
    def test_unescape_nfkc_controls_and_keep_casing(self):
        raw = "Tom &amp; Jerry \ufb01nance\x07 NEWS"
        self.assertEqual(clean.clean_text(raw), "Tom & Jerry finance NEWS")

    def test_removes_urls_emails_and_collapses_whitespace(self):
        raw = "Check https://example.com/x?utm_source=finviz or www.example.com now.\n\n" \
              "Contact  news@example.com   for   details."
        self.assertEqual(
            clean.clean_text(raw),
            "Check or now.\nContact for details.",
        )

    def test_strips_press_release_and_read_time_lines(self):
        raw = ("8 min read\n"
               "ADVERTISEMENT This is a paid press release. Contact the press release distributor.\n"
               "Real headline here\n"
               "This is a paid press release duplicate line\n"
               "Footer body text")
        self.assertEqual(clean.clean_text(raw), "Real headline here\nFooter body text")

    def test_strips_boilerplate_lines_and_social_handles(self):
        raw = ("Advertisement\n"
               "Real headline here\n"
               "Read more: something\n"
               "Share this article\n"
               "Related coverage: other story\n"
               "@Reuters\n"
               "Footer line")
        self.assertEqual(clean.clean_text(raw), "Real headline here\nFooter line")

    def test_empty_and_none(self):
        self.assertEqual(clean.clean_text(""), "")
        self.assertEqual(clean.clean_text(None), "")


class TestPublishedUtc(unittest.TestCase):
    def test_winter_est_is_utc_minus_5(self):
        self.assertEqual(
            util.finviz_published_utc("2026-12-03", "09:30AM"),
            "2026-12-03T14:30:00+00:00",
        )

    def test_summer_edt_is_utc_minus_4(self):
        self.assertEqual(
            util.finviz_published_utc("2026-06-15", "09:30AM"),
            "2026-06-15T13:30:00+00:00",
        )

    def test_pm_and_midnight_edge_cases(self):
        self.assertEqual(
            util.finviz_published_utc("2026-12-03", "12:00AM"),
            "2026-12-03T05:00:00+00:00",
        )
        self.assertEqual(
            util.finviz_published_utc("2026-12-03", "01:15PM"),
            "2026-12-03T18:15:00+00:00",
        )

    def test_missing_date_or_bad_time(self):
        self.assertIsNone(util.finviz_published_utc(None, "09:30AM"))
        self.assertIsNone(util.finviz_published_utc("not-a-date", "09:30AM"))
        self.assertIsNone(util.finviz_published_utc("2026-12-03", "garbage"))

    def test_missing_time_defaults_to_midnight_et(self):
        self.assertEqual(
            util.finviz_published_utc("2026-12-03", None),
            "2026-12-03T05:00:00+00:00",
        )


class TestBuildCleanArticles(TempDbTestCase):
    def test_end_to_end_filters_and_defaults(self):
        good = seed_article(self.conn, "Markets rally as tech leads gains")
        seed_article(self.conn, "OK", url="https://example.com/short",
                     published_date="2026-12-04", published_time="08:00AM")
        seed_article(self.conn, "Markets rally as tech leads gains",
                     url="https://example.com/dup", published_date="2026-12-04",
                     published_time="10:00AM")
        seed_article(self.conn, "Pending headline without content",
                     url="https://example.com/pending", status="pending")
        summary = clean.build_clean_articles(self.conn)
        self.assertEqual(summary["rows_in"], 4)
        self.assertEqual(summary["rows_out"], 2)
        self.assertEqual(summary["reasons"], {"too_short": 1, "duplicate": 1})
        rows = self.conn.execute(
            "SELECT * FROM clean_articles ORDER BY published_at").fetchall()
        self.assertEqual(len(rows), 2)
        first = rows[0]
        self.assertEqual(first["article_id"], good)
        self.assertEqual(first["ticker"], "SLGL")
        self.assertEqual(first["source"], "Reuters")
        self.assertEqual(first["published_at"], "2026-12-03T14:30:00+00:00")
        self.assertEqual(first["text"], "Markets rally as tech leads gains")
        self.assertEqual(first["text_hash"], clean.text_hash(first["text"]))
        self.assertIsNone(first["content_clean"])
        self.assertTrue(first["cleaned_at"])

    def test_content_first_uses_content_only_when_present(self):
        body = "Full article body with plenty of text to score here."
        seed_article(self.conn, "Headline one", url="https://example.com/a1",
                     status="success", content=body)
        seed_article(self.conn, "Headline two", url="https://example.com/a2",
                     status="pending")
        summary = clean.build_clean_articles(self.conn, text_source="content_first")
        self.assertEqual(summary["rows_out"], 2)
        rows = self.conn.execute(
            "SELECT text, content_clean FROM clean_articles ORDER BY article_id").fetchall()
        self.assertEqual(rows[0]["text"], body)
        self.assertEqual(rows[0]["content_clean"], body)
        self.assertEqual(rows[1]["text"], "Headline two")
        self.assertIsNone(rows[1]["content_clean"])

    def test_headline_source_ignores_content(self):
        body = "Full article body with plenty of text to score here."
        seed_article(self.conn, "Headline one", url="https://example.com/a1",
                     status="success", content=body)
        clean.build_clean_articles(self.conn, text_source="headline")
        row = self.conn.execute("SELECT text, content_clean FROM clean_articles").fetchone()
        self.assertEqual(row["text"], "Headline one")
        self.assertEqual(row["content_clean"], body)

    def test_dedupe_keeps_earliest_published_at(self):
        seed_article(self.conn, "Same story everywhere", url="https://example.com/late",
                     published_date="2026-12-04", published_time="10:00AM")
        early = seed_article(self.conn, "Same story everywhere", url="https://example.com/early",
                             published_date="2026-12-03", published_time="09:30AM")
        summary = clean.build_clean_articles(self.conn)
        self.assertEqual(summary["rows_out"], 1)
        self.assertEqual(summary["reasons"]["duplicate"], 1)
        row = self.conn.execute("SELECT article_id, published_at FROM clean_articles").fetchone()
        self.assertEqual(row["article_id"], early)
        self.assertEqual(row["published_at"], "2026-12-03T14:30:00+00:00")

    def test_rebuild_is_idempotent(self):
        seed_article(self.conn, "Markets rally as tech leads gains")
        seed_article(self.conn, "Another distinct headline today")
        first = clean.build_clean_articles(self.conn)
        second = clean.build_clean_articles(self.conn)
        self.assertEqual(first, second)
        n = self.conn.execute("SELECT COUNT(*) n FROM clean_articles").fetchone()["n"]
        self.assertEqual(n, 2)

    def test_invalid_text_source_rejected(self):
        with self.assertRaises(ValueError):
            clean.build_clean_articles(self.conn, text_source="bogus")

    def test_rebuild_preserves_ids_when_scores_exist(self):
        seed_article(self.conn, "Markets rally as tech leads gains")
        clean.build_clean_articles(self.conn)
        clean_id = self.conn.execute("SELECT id FROM clean_articles").fetchone()["id"]
        self.conn.execute(
            "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at) VALUES (?,?,?,?,?)",
            (clean_id, "cardiffnlp@3216a57", "positive", 0.9, util.iso(util.utcnow())),
        )
        self.conn.commit()
        summary = clean.build_clean_articles(self.conn)
        self.assertEqual(summary["rows_out"], 1)
        row = self.conn.execute("SELECT id FROM clean_articles").fetchone()
        self.assertEqual(row["id"], clean_id)
        n = self.conn.execute("SELECT COUNT(*) n FROM sentiment_scores").fetchone()["n"]
        self.assertEqual(n, 1)

    def test_cli(self):
        self.conn.close()
        seed_conn = db.get_conn(self.db_path)
        seed_article(seed_conn, "Markets rally as tech leads gains")
        seed_conn.close()
        rc = clean.main(["--db", self.db_path])
        self.assertEqual(rc, 0)

    def test_records_text_source_on_rows_and_clean_runs(self):
        seed_article(self.conn, "Markets rally as tech leads gains")
        summary = clean.build_clean_articles(self.conn, text_source="headline")
        self.assertEqual(summary["text_source"], "headline")
        row = self.conn.execute("SELECT text_source FROM clean_articles").fetchone()
        self.assertEqual(row["text_source"], "headline")
        run = self.conn.execute("SELECT text_source, rows_in, rows_out FROM clean_runs").fetchone()
        self.assertEqual(run["text_source"], "headline")
        self.assertEqual(run["rows_in"], 1)
        self.assertEqual(run["rows_out"], 1)

    def test_rebuild_with_different_text_source_updates_column(self):
        body = "Full article body with plenty of text to score here."
        seed_article(self.conn, "Headline one", url="https://example.com/a1",
                     status="success", content=body)
        clean.build_clean_articles(self.conn, text_source="headline")
        clean.build_clean_articles(self.conn, text_source="content_first")
        row = self.conn.execute("SELECT text, text_source FROM clean_articles").fetchone()
        self.assertEqual(row["text"], body)
        self.assertEqual(row["text_source"], "content_first")
        runs = self.conn.execute("SELECT text_source FROM clean_runs ORDER BY id").fetchall()
        self.assertEqual([r["text_source"] for r in runs], ["headline", "content_first"])


if __name__ == "__main__":
    unittest.main()

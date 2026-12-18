import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import clean
import db
import sentiment
import util


def seed_article(conn, headline, *, ticker="slgl", url=None, published_date="2026-12-03",
                 published_time="09:30AM"):
    if url is None:
        url = f"https://example.com/{abs(hash(headline)) % 10**8}"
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


def keyword_scorer(label_for_text, id2label=None):
    def score(texts):
        return [{"label": label_for_text(t), "score": 0.91} for t in texts]
    if id2label is not None:
        score.id2label = id2label
    return score


class TempDbTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "sentiment.db")
        self.conn = db.get_conn(self.db_path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def seed_clean(self, headlines=("Markets rally today", "Shares plunge on weak guidance",
                                   "Analysts remain neutral on the stock")):
        for h in headlines:
            seed_article(self.conn, h)
        clean.build_clean_articles(self.conn)
        return self.conn.execute("SELECT id, ticker, published_at, text FROM clean_articles ORDER BY id").fetchall()


class TestCanonicalLabel(unittest.TestCase):
    def test_word_labels_pass_through(self):
        for label in sentiment.CANONICAL_LABELS:
            self.assertEqual(sentiment.canonical_label(label.upper()), label)

    def test_label_n_resolved_via_id2label(self):
        id2label = {0: "negative", 1: "neutral", 2: "positive"}
        self.assertEqual(sentiment.canonical_label("LABEL_0", id2label), "negative")
        self.assertEqual(sentiment.canonical_label("LABEL_2", id2label), "positive")

    def test_finbert_label_order_resolved_via_id2label(self):
        for id2label in (
            {0: "positive", 1: "negative", 2: "neutral"},
            {"0": "positive", "1": "negative", "2": "neutral"},
        ):
            with self.subTest(id2label=id2label):
                self.assertEqual(sentiment.canonical_label("LABEL_0", id2label), "positive")
                self.assertEqual(sentiment.canonical_label("LABEL_1", id2label), "negative")
                self.assertEqual(sentiment.canonical_label("LABEL_2", id2label), "neutral")

    def test_two_class_sst2_mapping_has_no_neutral(self):
        id2label = {0: "LABEL_0", 1: "LABEL_1"}
        self.assertEqual(sentiment.canonical_label("LABEL_0", id2label), "negative")
        self.assertEqual(sentiment.canonical_label("LABEL_1", id2label), "positive")

    def test_unknown_label_rejected(self):
        with self.assertRaises(ValueError):
            sentiment.canonical_label("LABEL_9", {0: "LABEL_0"})
        with self.assertRaises(ValueError):
            sentiment.canonical_label("ecstatic")


class TestScorePending(TempDbTestCase):
    def test_scores_all_unscored_with_pinned_model_tag(self):
        rows = self.seed_clean()
        scorer = keyword_scorer(lambda t: "positive")
        summary = sentiment.score_pending(self.conn, "cardiffnlp", scorer=scorer)
        self.assertEqual(summary["scored"], 3)
        self.assertEqual(summary["model"], "cardiffnlp@3216a57")
        self.assertEqual(summary["labels"], {"negative": 0, "neutral": 0, "positive": 3})
        stored = self.conn.execute(
            "SELECT clean_id, model, label, confidence, scored_at FROM sentiment_scores ORDER BY clean_id"
        ).fetchall()
        self.assertEqual([r["clean_id"] for r in stored], [r["id"] for r in rows])
        self.assertTrue(all(r["model"] == "cardiffnlp@3216a57" for r in stored))
        self.assertTrue(all(r["label"] == "positive" and r["confidence"] == 0.91 for r in stored))
        self.assertTrue(all(r["scored_at"] for r in stored))

    def test_rerun_is_idempotent_and_never_double_scores(self):
        self.seed_clean()
        first = sentiment.score_pending(self.conn, "cardiffnlp", scorer=keyword_scorer(lambda t: "neutral"))
        second = sentiment.score_pending(self.conn, "cardiffnlp", scorer=keyword_scorer(lambda t: "positive"))
        self.assertEqual(first["scored"], 3)
        self.assertEqual(second["scored"], 0)
        n = self.conn.execute("SELECT COUNT(*) n FROM sentiment_scores").fetchone()["n"]
        self.assertEqual(n, 3)
        labels = {r["label"] for r in self.conn.execute("SELECT label FROM sentiment_scores")}
        self.assertEqual(labels, {"neutral"})

    def test_models_are_scored_independently(self):
        self.seed_clean(("Markets rally today",))
        sentiment.score_pending(self.conn, "cardiffnlp", scorer=keyword_scorer(lambda t: "positive"))
        sst2_id2label = {0: "LABEL_0", 1: "LABEL_1"}
        summary = sentiment.score_pending(
            self.conn, "distilbert",
            scorer=keyword_scorer(lambda t: "LABEL_1", id2label=sst2_id2label),
        )
        self.assertEqual(summary["model"], "distilbert@714eb0f")
        self.assertEqual(summary["scored"], 1)
        self.assertEqual(summary["labels"]["positive"], 1)
        finbert_id2label = {0: "positive", 1: "negative", 2: "neutral"}
        summary = sentiment.score_pending(
            self.conn, "finbert",
            scorer=keyword_scorer(lambda t: "LABEL_2", id2label=finbert_id2label),
        )
        self.assertEqual(summary["model"], "finbert@0bc2ac1")
        self.assertEqual(summary["labels"]["neutral"], 1)
        models = {r["model"] for r in self.conn.execute("SELECT DISTINCT model FROM sentiment_scores")}
        self.assertEqual(models, {"cardiffnlp@3216a57", "finbert@0bc2ac1", "distilbert@714eb0f"})

    def test_ticker_filter_and_limit(self):
        seed_article(self.conn, "AAA headline one", ticker="aaa")
        seed_article(self.conn, "BBB headline two", ticker="bbb")
        seed_article(self.conn, "BBB headline three", ticker="bbb",
                     published_date="2026-12-04", published_time="08:00AM")
        clean.build_clean_articles(self.conn)
        summary = sentiment.score_pending(self.conn, "cardiffnlp", ticker="bbb",
                                          scorer=keyword_scorer(lambda t: "negative"))
        self.assertEqual(summary["scored"], 2)
        summary = sentiment.score_pending(self.conn, "cardiffnlp", limit=1,
                                          scorer=keyword_scorer(lambda t: "negative"))
        self.assertEqual(summary["scored"], 1)
        row = self.conn.execute("SELECT c.ticker FROM sentiment_scores s JOIN clean_articles c ON c.id=s.clean_id").fetchone()
        self.assertEqual(row["ticker"], "AAA")

    def test_selection_orders_by_published_at(self):
        seed_article(self.conn, "Older headline here", published_date="2026-12-01", published_time="09:00AM")
        seed_article(self.conn, "Newer headline here", published_date="2026-12-04", published_time="09:00AM")
        clean.build_clean_articles(self.conn)
        seen = []
        def scorer(texts):
            seen.extend(texts)
            return [{"label": "neutral", "score": 0.5} for _ in texts]
        sentiment.score_pending(self.conn, "cardiffnlp", limit=1, scorer=scorer)
        self.assertEqual(seen, ["Older headline here"])

    def test_batches_in_groups(self):
        self.seed_clean(tuple(f"Headline number {i} here" for i in range(5)))
        sizes = []
        def scorer(texts):
            sizes.append(len(texts))
            return [{"label": "neutral", "score": 0.5} for _ in texts]
        sentiment.score_pending(self.conn, "cardiffnlp", batch_size=2, scorer=scorer)
        self.assertEqual(sizes, [2, 2, 1])

    def test_unknown_model_key_rejected(self):
        with self.assertRaises(ValueError):
            sentiment.score_pending(self.conn, "bogus", scorer=keyword_scorer(lambda t: "positive"))


class TestCli(TempDbTestCase):
    def test_main_with_mocked_pipeline(self):
        self.seed_clean(("Markets rally today", "Shares plunge on weak guidance"))
        fake_pipe = mock.Mock()
        fake_pipe.model.config.id2label = {0: "negative", 1: "neutral", 2: "positive"}
        fake_pipe.side_effect = lambda texts, batch_size=16, truncation=True: [
            {"label": "LABEL_2" if "rally" in t else "LABEL_0", "score": 0.88} for t in texts
        ]
        self.conn.close()
        with mock.patch("sentiment.build_pipeline", return_value=fake_pipe):
            rc = sentiment.main(["--db", self.db_path])
        self.assertEqual(rc, 0)
        conn = db.get_conn(self.db_path)
        rows = conn.execute("SELECT label FROM sentiment_scores ORDER BY clean_id").fetchall()
        self.assertEqual([r["label"] for r in rows], ["positive", "negative"])
        conn.close()

    def test_distinct_text_sources_detects_mixed_scores(self):
        self.seed_clean(("Markets rally today", "Shares plunge on weak guidance"))
        rows = self.conn.execute("SELECT id FROM clean_articles ORDER BY id").fetchall()
        model = sentiment.model_tag("cardiffnlp")
        for i, row in enumerate(rows):
            ts = "headline" if i == 0 else "content_first"
            self.conn.execute(
                "INSERT INTO sentiment_scores (clean_id, model, label, confidence, scored_at, text_source) VALUES (?,?,?,?,?,?)",
                (row["id"], model, "positive", 0.9, util.iso(util.utcnow()), ts),
            )
        self.conn.commit()
        sources = db.distinct_text_sources(self.conn, model=model)
        self.assertEqual(set(sources), {"headline", "content_first"})
        sources = db.distinct_text_sources(self.conn, model=sentiment.model_tag("distilbert"))
        self.assertEqual(sources, [])

    def test_score_pending_snapshots_text_source(self):
        seed_article(self.conn, "Markets rally today")
        clean.build_clean_articles(self.conn, text_source="content_first")
        sentiment.score_pending(self.conn, "cardiffnlp", scorer=keyword_scorer(lambda t: "positive"))
        row = self.conn.execute("SELECT text_source FROM sentiment_scores").fetchone()
        self.assertEqual(row["text_source"], "content_first")

    def test_main_all_runs_every_model(self):
        self.seed_clean(("Markets rally today",))
        self.conn.close()
        with mock.patch("sentiment.build_pipeline") as bp:
            bp.return_value = mock.Mock(side_effect=lambda texts, **kw: [{"label": "positive", "score": 0.9} for _ in texts])
            rc = sentiment.main(["--db", self.db_path, "--all"])
        self.assertEqual(rc, 0)
        conn = db.get_conn(self.db_path)
        models = {r["model"] for r in conn.execute("SELECT DISTINCT model FROM sentiment_scores")}
        self.assertEqual(models, {"cardiffnlp@3216a57", "finbert@0bc2ac1", "distilbert@714eb0f"})
        conn.close()


if __name__ == "__main__":
    unittest.main()

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from util import utcnow

DB_PATH = Path(__file__).resolve().parent / "data" / "sentiment.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL,
    url TEXT NOT NULL,
    url_norm TEXT NOT NULL UNIQUE,
    headline TEXT NOT NULL,
    headline_hash TEXT NOT NULL,
    source TEXT,
    published_date TEXT,
    published_time TEXT,
    discovered_at TEXT NOT NULL,
    content TEXT,
    content_hash TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    content_scraped_at TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_retry_at TEXT,
    last_error TEXT
);
CREATE TABLE IF NOT EXISTS bad_content (
    id INTEGER PRIMARY KEY,
    article_id INTEGER NOT NULL REFERENCES articles(id),
    fetched_at TEXT NOT NULL,
    http_status INTEGER,
    reason TEXT NOT NULL,
    raw_excerpt TEXT
);
CREATE TABLE IF NOT EXISTS scrape_runs (
    ticker TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fundamentals (
    id INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL,
    scraped_at TEXT NOT NULL,
    current_price REAL,
    target_price REAL,
    analyst_rating TEXT,
    raw_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clean_articles (
    id INTEGER PRIMARY KEY,
    article_id INTEGER NOT NULL REFERENCES articles(id),
    ticker TEXT NOT NULL,
    source TEXT,
    url_norm TEXT NOT NULL,
    published_at TEXT,
    headline_clean TEXT NOT NULL,
    content_clean TEXT,
    text TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    text_source TEXT NOT NULL DEFAULT 'headline',
    cleaned_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clean_runs (
    id INTEGER PRIMARY KEY,
    cleaned_at TEXT NOT NULL,
    text_source TEXT NOT NULL,
    rows_in INTEGER NOT NULL,
    rows_out INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sentiment_scores (
    id INTEGER PRIMARY KEY,
    clean_id INTEGER NOT NULL REFERENCES clean_articles(id),
    model TEXT NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    scored_at TEXT NOT NULL,
    text_source TEXT NOT NULL DEFAULT 'headline',
    UNIQUE(clean_id, model)
);
"""


def get_conn(db_path=None):
    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def last_run_at(conn, ticker):
    row = conn.execute(
        "SELECT MAX(fetched_at) AS last FROM scrape_runs WHERE ticker=?", (ticker,)
    ).fetchone()
    return row["last"] if row else None


def within_cooldown(conn, ticker, cooldown_hours):
    last = last_run_at(conn, ticker)
    if not last:
        return False
    last_dt = datetime.fromisoformat(last)
    return (utcnow() - last_dt) < timedelta(hours=cooldown_hours)


def insert_article(conn, ticker, article, discovered_at):
    cur = conn.execute(
        """INSERT OR IGNORE INTO articles
           (ticker, url, url_norm, headline, headline_hash, source,
            published_date, published_time, discovered_at, status, attempts)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0)""",
        (
            ticker, article["url"], article["url_norm"], article["headline"],
            article["headline_hash"], article["source"],
            article["published_date"], article["published_time"], discovered_at,
        ),
    )
    return cur.rowcount


def record_scrape_run(conn, ticker, fetched_at):
    conn.execute("INSERT INTO scrape_runs (ticker, fetched_at) VALUES (?, ?)", (ticker, fetched_at))


def record_fundamentals(conn, ticker, scraped_at, fundamentals):
    conn.execute(
        """INSERT INTO fundamentals
           (ticker, scraped_at, current_price, target_price, analyst_rating, raw_json)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            ticker, scraped_at, fundamentals["current_price"], fundamentals["target_price"],
            fundamentals["analyst_rating"], json.dumps(fundamentals["raw"], sort_keys=True),
        ),
    )


def success_content_hashes(conn):
    return [
        row["content_hash"]
        for row in conn.execute(
            "SELECT content_hash FROM articles WHERE content_hash IS NOT NULL AND status='success'"
        )
    ]


def select_pending(conn, now_iso, limit):
    return conn.execute(
        """SELECT id, ticker, url, url_norm, attempts FROM articles
           WHERE status='pending' AND content IS NULL
             AND (next_retry_at IS NULL OR next_retry_at <= ?)
           ORDER BY published_date DESC, id ASC LIMIT ?""",
        (now_iso, limit),
    ).fetchall()


def mark_content_success(conn, article_id, text, content_hash, scraped_at, attempts):
    conn.execute(
        """UPDATE articles SET content=?, content_hash=?, status='success',
           content_scraped_at=?, attempts=?, last_error=NULL WHERE id=?""",
        (text, content_hash, scraped_at, attempts, article_id),
    )


def mark_content_bad(conn, article_id, attempts, reason, fetched_at, http_status, raw_excerpt):
    conn.execute(
        "UPDATE articles SET status='bad', attempts=?, last_error=? WHERE id=?",
        (attempts, reason, article_id),
    )
    conn.execute(
        """INSERT INTO bad_content (article_id, fetched_at, http_status, reason, raw_excerpt)
           VALUES (?, ?, ?, ?, ?)""",
        (article_id, fetched_at, http_status, reason, raw_excerpt),
    )


def mark_fetch_error(conn, article_id, status, attempts, next_retry_at, error):
    conn.execute(
        """UPDATE articles SET status=?, attempts=?, next_retry_at=?, last_error=?
           WHERE id=?""",
        (status, attempts, next_retry_at, error, article_id),
    )


def distinct_text_sources(conn, model=None):
    """Distinct text_source values recorded on sentiment_scores rows.
    Used to warn when a comparison spans mixed TEXT_SOURCE rebuilds."""
    sql = "SELECT DISTINCT text_source FROM sentiment_scores"
    params = []
    if model:
        sql += " WHERE model = ?"
        params.append(model)
    return [row["text_source"] for row in conn.execute(sql, params).fetchall()]

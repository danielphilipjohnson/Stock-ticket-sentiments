#!/usr/bin/env python3
"""Part 1: Fetching documents (finviz list + content ingest).

Phase A: finviz quote page -> SQLite (news list + fundamentals, deduped).
Phase B: pending article rows -> article pages -> SQLite content.

CLI: ingest TICKER... [--force] | content [--limit n] | run TICKER |
     watchlist | status
"""

import argparse
import hashlib
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup

DB_PATH = Path(__file__).resolve().parent / "data" / "sentiment.db"
FINVIZ_QUOTE = "https://finviz.com/quote.ashx?t={ticker}"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36 TickerSentimentAnalyzer/1.0"
)
DEFAULT_COOLDOWN_HOURS = 6
DEFAULT_CONTENT_LIMIT = 20
MIN_CONTENT_CHARS = 500
SIMHASH_BITS = 64
SIMHASH_MAX_HAMMING = 3
ENGLISH_STOPWORD_RATIO = 0.15
REQUEST_TIMEOUT = 20
TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "dclid", "mc_cid", "mc_eid", "igshid", "si", "spm",
    "ref", "ref_src", "_hsenc", "_hsmi",
}
PAYWALL_MARKERS = [
    "subscribe to read", "subscribe now", "subscribe to continue",
    "this article is for subscribers", "sign in to read", "login to continue",
    "paywall", "premium content", "unlock this article", "become a subscriber",
]
BLOCKED_HTTP_STATUS = {401, 402, 403, 404, 429}
DEFAULT_WATCHLIST = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL", "AMD", "PLTR", "SLGL"]

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "for", "on",
    "with", "at", "by", "is", "are", "was", "were", "be", "been", "it",
    "this", "that", "as", "from", "which", "will", "would", "can", "could",
    "has", "have", "had", "not", "we", "you", "they", "he", "she", "its",
    "their", "our", "about", "into", "over", "after", "before", "between",
    "per", "via", "there", "here",
}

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
"""


class FetchError(Exception):
    def __init__(self, status=None, message=""):
        self.status = status
        self.message = message
        super().__init__(f"HTTP {status}: {message}" if status else message)


def utcnow():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def get_conn(db_path=None):
    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def http_get(url, timeout=REQUEST_TIMEOUT):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise FetchError(status=e.code, message=e.reason) from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise FetchError(message=str(e)) from e


def normalize_url(url):
    p = urlparse(url.strip())
    netloc = (p.netloc or "").lower()
    query = sorted(
        (k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS
    )
    path = p.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((p.scheme.lower(), netloc, path, "", urlencode(query), ""))


def headline_hash(headline):
    normalized = " ".join(headline.lower().split())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def simhash(text, bits=SIMHASH_BITS):
    v = [0] * bits
    words = re.findall(r"[a-z0-9]+", text.lower())
    shingles = [" ".join(words[i:i + 3]) for i in range(max(len(words) - 2, 0))]
    if not shingles:
        shingles = words or [""]
    for shingle in shingles:
        h = int(hashlib.md5(shingle.encode("utf-8")).hexdigest(), 16)
        for i in range(bits):
            v[i] += 1 if (h >> i) & 1 else -1
    fingerprint = 0
    for i in range(bits):
        if v[i] > 0:
            fingerprint |= 1 << i
    return fingerprint


def hamming(a, b):
    return bin(a ^ b).count("1")


class _TextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "template", "head", "nav", "footer", "header"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def extract_text(html):
    try:
        import trafilatura
        text = trafilatura.extract(html)
        if text:
            return text
    except ImportError:
        pass
    parser = _TextExtractor()
    parser.feed(html)
    return "\n".join(parser.parts)


def english_stopword_ratio(text):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 0.0
    return sum(1 for w in words if w in STOPWORDS) / len(words)


def content_quality_reason(text, conn):
    lowered = text.lower()
    for marker in PAYWALL_MARKERS:
        if marker in lowered:
            return f"paywall:{marker}"
    if len(text) < MIN_CONTENT_CHARS:
        return f"too_short:{len(text)}"
    if english_stopword_ratio(text) < ENGLISH_STOPWORD_RATIO:
        return "non_english"
    new_hash = simhash(text)
    for row in conn.execute(
        "SELECT content_hash FROM articles WHERE content_hash IS NOT NULL AND status='success'"
    ):
        try:
            existing = int(row["content_hash"], 16)
        except (ValueError, TypeError):
            continue
        if hamming(new_hash, existing) <= SIMHASH_MAX_HAMMING:
            return "duplicate"
    return None


_DATE_RE = re.compile(r"^([A-Z][a-z]{2})-(\d{2})-(\d{2})$")
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})\s*(AM|PM)$", re.IGNORECASE)


def _parse_finviz_date(label, today):
    label = label.strip()
    if label.lower() == "today":
        return today
    if label.lower() == "yesterday":
        return today - timedelta(days=1)
    m = _DATE_RE.match(label)
    if m:
        month, day, year = m.groups()
        try:
            return datetime.strptime(f"{month}-{day}-20{year}", "%b-%d-%Y").date()
        except ValueError:
            return None
    return None


def parse_news_table(html):
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="news-table")
    if table is None:
        return []
    today = utcnow().date()
    current_date = today
    rows = []
    for tr in table.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        first = tds[0].get_text(strip=True)
        if _TIME_RE.match(first):
            published_time = first.upper().replace(" ", "")
            link = tds[1].find("a", href=True)
            if link is None:
                continue
            headline = link.get_text(strip=True)
            if not headline:
                continue
            url = urljoin("https://finviz.com/", link["href"])
            rest = [s for s in tds[1].stripped_strings if s != headline]
            source = " ".join(rest).strip("() ").strip() or None
            rows.append({
                "url": url,
                "headline": headline,
                "source": source,
                "published_date": current_date.isoformat(),
                "published_time": published_time,
            })
        else:
            parsed = _parse_finviz_date(first, today)
            if parsed is not None:
                current_date = parsed
    return rows


def _parse_price(value):
    cleaned = re.sub(r"[^0-9.\-]", "", value or "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_fundamentals(html):
    soup = BeautifulSoup(html, "html.parser")
    result = {"current_price": None, "target_price": None, "analyst_rating": None, "raw": {}}
    table = soup.find("table", class_=re.compile("snapshot-table2"))
    if table is not None:
        cells = [td.get_text(strip=True) for td in table.find_all("td")]
        for i in range(0, len(cells) - 1, 2):
            label, value = cells[i], cells[i + 1]
            result["raw"][label] = value
            if label == "Price":
                result["current_price"] = _parse_price(value)
            elif label == "Target Price":
                result["target_price"] = _parse_price(value)
    rating_el = soup.find(class_=re.compile("rating", re.IGNORECASE))
    if rating_el is not None:
        rating = rating_el.get_text(strip=True)
        if rating:
            result["analyst_rating"] = rating
    if result["analyst_rating"] is None and "Analyst Recom" in result["raw"]:
        result["analyst_rating"] = result["raw"]["Analyst Recom"]
    return result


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


def ingest_ticker(conn, ticker, force=False, cooldown_hours=DEFAULT_COOLDOWN_HOURS,
                  fetcher=http_get, sleep_before=0.0):
    ticker = ticker.upper()
    if sleep_before:
        time.sleep(sleep_before)
    if not force and within_cooldown(conn, ticker, cooldown_hours):
        return {"ticker": ticker, "skipped": True, "new_articles": 0}
    status_code, html = fetcher(FINVIZ_QUOTE.format(ticker=ticker))
    news = parse_news_table(html)
    fundamentals = parse_fundamentals(html)
    now = iso(utcnow())
    new_count = 0
    for row in news:
        cur = conn.execute(
            """INSERT OR IGNORE INTO articles
               (ticker, url, url_norm, headline, headline_hash, source,
                published_date, published_time, discovered_at, status, attempts)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0)""",
            (
                ticker, row["url"], normalize_url(row["url"]), row["headline"],
                headline_hash(row["headline"]), row["source"],
                row["published_date"], row["published_time"], now,
            ),
        )
        new_count += cur.rowcount
    conn.execute("INSERT INTO scrape_runs (ticker, fetched_at) VALUES (?, ?)", (ticker, now))
    import json
    conn.execute(
        """INSERT INTO fundamentals
           (ticker, scraped_at, current_price, target_price, analyst_rating, raw_json)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            ticker, now, fundamentals["current_price"], fundamentals["target_price"],
            fundamentals["analyst_rating"], json.dumps(fundamentals["raw"], sort_keys=True),
        ),
    )
    conn.commit()
    return {"ticker": ticker, "skipped": False, "new_articles": new_count, "total_news": len(news)}


def _backoff_dt(attempts, now):
    hours = min(2 ** max(attempts - 1, 0), 24)
    return now + timedelta(hours=hours)


def fetch_pending_content(conn, limit=DEFAULT_CONTENT_LIMIT, fetcher=http_get,
                          sleep_per_domain=1.0, now=None):
    now = now or utcnow()
    rows = conn.execute(
        """SELECT id, ticker, url, url_norm, attempts FROM articles
           WHERE status='pending' AND content IS NULL
             AND (next_retry_at IS NULL OR next_retry_at <= ?)
           ORDER BY published_date DESC, id ASC LIMIT ?""",
        (iso(now), limit),
    ).fetchall()
    domain_last_fetch = {}
    results = {"success": 0, "bad": 0, "blocked": 0, "retry": 0}
    for row in rows:
        domain = urlparse(row["url_norm"]).netloc.lower()
        elapsed = time.monotonic() - domain_last_fetch.get(domain, 0.0)
        if elapsed < sleep_per_domain:
            time.sleep(sleep_per_domain - elapsed)
        domain_last_fetch[domain] = time.monotonic()
        attempts = row["attempts"] + 1
        try:
            status_code, html = fetcher(row["url"])
        except FetchError as e:
            new_status = "blocked" if e.status in BLOCKED_HTTP_STATUS else "pending"
            conn.execute(
                """UPDATE articles SET status=?, attempts=?, next_retry_at=?, last_error=?
                   WHERE id=?""",
                (new_status, attempts, iso(_backoff_dt(attempts, now)), str(e), row["id"]),
            )
            results["blocked" if new_status == "blocked" else "retry"] += 1
            continue
        text = extract_text(html)
        reason = content_quality_reason(text, conn)
        if reason is None:
            conn.execute(
                """UPDATE articles SET content=?, content_hash=?, status='success',
                   content_scraped_at=?, attempts=?, last_error=NULL WHERE id=?""",
                (text, f"{simhash(text):016x}", iso(now), attempts, row["id"]),
            )
            results["success"] += 1
        else:
            conn.execute(
                """UPDATE articles SET status='bad', attempts=?, last_error=? WHERE id=?""",
                (attempts, reason, row["id"]),
            )
            conn.execute(
                """INSERT INTO bad_content (article_id, fetched_at, http_status, reason, raw_excerpt)
                   VALUES (?, ?, ?, ?, ?)""",
                (row["id"], iso(now), status_code, reason, text[:500]),
            )
            results["bad"] += 1
    conn.commit()
    return results


def cmd_ingest(args):
    conn = get_conn(args.db)
    total_new = 0
    for i, ticker in enumerate(args.tickers):
        result = ingest_ticker(
            conn, ticker, force=args.force, cooldown_hours=args.cooldown_hours,
            sleep_before=1.0 if i > 0 else 0.0,
        )
        if result["skipped"]:
            print(f"{ticker}: skipped (fetched within {args.cooldown_hours}h cooldown, use --force)")
        else:
            print(f"{ticker}: {result['new_articles']} new / {result['total_news']} headlines")
            total_new += result["new_articles"]
    conn.close()
    return 0


def cmd_content(args):
    conn = get_conn(args.db)
    results = fetch_pending_content(conn, limit=args.limit)
    conn.close()
    print(f"content pass: {results}")
    return 0


def cmd_run(args):
    conn = get_conn(args.db)
    result = ingest_ticker(conn, args.ticker, force=args.force)
    print(f"{args.ticker}: {result['new_articles']} new / {result.get('total_news', 0)} headlines"
          if not result["skipped"] else f"{args.ticker}: skipped (cooldown)")
    results = fetch_pending_content(conn, limit=args.limit)
    conn.close()
    print(f"content pass: {results}")
    return 0


def cmd_watchlist(args):
    conn = get_conn(args.db)
    for i, ticker in enumerate(DEFAULT_WATCHLIST):
        result = ingest_ticker(conn, ticker, force=args.force,
                               sleep_before=1.0 if i > 0 else 0.0)
        if result["skipped"]:
            print(f"{ticker}: skipped (cooldown)")
        else:
            print(f"{ticker}: {result['new_articles']} new / {result['total_news']} headlines")
    results = fetch_pending_content(conn, limit=args.limit)
    conn.close()
    print(f"content pass: {results}")
    return 0


def cmd_status(args):
    conn = get_conn(args.db)
    rows = conn.execute(
        """SELECT ticker, status, COUNT(*) AS n FROM articles GROUP BY ticker, status
           ORDER BY ticker, status"""
    ).fetchall()
    current = None
    for row in rows:
        if row["ticker"] != current:
            current = row["ticker"]
            print(f"{current}:")
        print(f"  {row['status']:<8} {row['n']}")
    runs = conn.execute(
        "SELECT ticker, MAX(fetched_at) AS last FROM scrape_runs GROUP BY ticker ORDER BY ticker"
    ).fetchall()
    if runs:
        print("last finviz fetch:")
        for row in runs:
            print(f"  {row['ticker']:<8} {row['last']}")
    conn.close()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="scrape.py",
        description="Part 1: finviz list + content ingest into data/sentiment.db",
    )
    parser.add_argument("--db", default=str(DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="finviz news list -> SQLite for TICKER(s)")
    p_ingest.add_argument("tickers", nargs="+")
    p_ingest.add_argument("--force", action="store_true", help="bypass per-ticker cooldown")
    p_ingest.add_argument("--cooldown-hours", type=float, default=DEFAULT_COOLDOWN_HOURS)
    p_ingest.set_defaults(func=cmd_ingest)

    p_content = sub.add_parser("content", help="fetch pending article content")
    p_content.add_argument("--limit", type=int, default=DEFAULT_CONTENT_LIMIT)
    p_content.set_defaults(func=cmd_content)

    p_run = sub.add_parser("run", help="ingest + content pass for one TICKER")
    p_run.add_argument("ticker")
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--limit", type=int, default=DEFAULT_CONTENT_LIMIT)
    p_run.set_defaults(func=cmd_run)

    p_watch = sub.add_parser("watchlist", help="ingest + content over the default watchlist")
    p_watch.add_argument("--force", action="store_true")
    p_watch.add_argument("--limit", type=int, default=DEFAULT_CONTENT_LIMIT)
    p_watch.set_defaults(func=cmd_watchlist)

    p_status = sub.add_parser("status", help="DB summary")
    p_status.set_defaults(func=cmd_status)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

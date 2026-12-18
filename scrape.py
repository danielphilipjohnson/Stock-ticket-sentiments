#!/usr/bin/env python3
"""Part 1: Fetching documents (finviz list + content ingest).

Phase A: finviz quote page -> SQLite (news list + fundamentals, deduped).
Phase B: pending article rows -> article pages -> SQLite content.

CLI: ingest TICKER... [--force] | content [--limit n] | run TICKER |
     watchlist | status
"""

import argparse
import random
import sys
import time
from urllib.parse import urlparse

import db
import finviz
import textutil
from util import backoff_dt, iso, utcnow

DEFAULT_COOLDOWN_HOURS = 6
DEFAULT_CONTENT_LIMIT = 20
BLOCKED_HTTP_STATUS = {401, 402, 403, 404, 429}
# Polite-delay range between network requests: a random pick in [1s, 50s]
# looks less robotic than a fixed 1s and stays well clear of rate limits.
POLITE_SLEEP_MIN_S = 1.0
POLITE_SLEEP_MAX_S = 50.0


def polite_delay(rng=None):
    """Random polite delay in seconds, uniform in [POLITE_SLEEP_MIN_S, POLITE_SLEEP_MAX_S]."""
    return (rng if rng is not None else random).uniform(POLITE_SLEEP_MIN_S, POLITE_SLEEP_MAX_S)
DEFAULT_WATCHLIST = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL", "AMD", "PLTR", "SLGL"]
# Phase 3 hire trigger (named): watchlist beyond this many tickers per session
# means the pipeline has outgrown the single-session design.
HIRE_TRIGGER_MAX_SESSION_TICKERS = 10


def warn_if_hire_trigger_watchlist(tickers):
    if len(tickers) > HIRE_TRIGGER_MAX_SESSION_TICKERS:
        print(f"HIRE TRIGGER hit: {len(tickers)} tickers in session exceeds "
              f"MAX_SESSION_TICKERS={HIRE_TRIGGER_MAX_SESSION_TICKERS} — "
              "watchlist beyond 10 tickers per session")


def ingest_ticker(conn, ticker, force=False, cooldown_hours=DEFAULT_COOLDOWN_HOURS,
                  fetcher=finviz.http_get, sleep_before=0.0):
    ticker = ticker.upper()
    if sleep_before:
        time.sleep(sleep_before)
    if not force and db.within_cooldown(conn, ticker, cooldown_hours):
        return {"ticker": ticker, "skipped": True, "new_articles": 0}
    _, html = fetcher(finviz.FINVIZ_QUOTE.format(ticker=ticker))
    news = finviz.parse_news_table(html)
    fundamentals = finviz.parse_fundamentals(html)
    now = iso(utcnow())
    new_count = 0
    for row in news:
        article = dict(row)
        article["url_norm"] = textutil.normalize_url(row["url"])
        article["headline_hash"] = textutil.headline_hash(row["headline"])
        new_count += db.insert_article(conn, ticker, article, now)
    db.record_scrape_run(conn, ticker, now)
    db.record_fundamentals(conn, ticker, now, fundamentals)
    conn.commit()
    return {"ticker": ticker, "skipped": False, "new_articles": new_count, "total_news": len(news)}


def fetch_pending_content(conn, limit=DEFAULT_CONTENT_LIMIT, fetcher=finviz.http_get,
                          sleep_per_domain=None, now=None, rng=None):
    now = now or utcnow()
    rows = db.select_pending(conn, iso(now), limit)
    existing_hashes = list(db.success_content_hashes(conn))
    domain_last_fetch = {}
    results = {"success": 0, "bad": 0, "blocked": 0, "retry": 0}
    for row in rows:
        domain = urlparse(row["url_norm"]).netloc.lower()
        delay = sleep_per_domain if sleep_per_domain is not None else polite_delay(rng)
        elapsed = time.monotonic() - domain_last_fetch.get(domain, 0.0)
        if elapsed < delay:
            time.sleep(delay - elapsed)
        domain_last_fetch[domain] = time.monotonic()
        attempts = row["attempts"] + 1
        try:
            status_code, html = fetcher(row["url"])
        except finviz.FetchError as e:
            new_status = "blocked" if e.status in BLOCKED_HTTP_STATUS else "pending"
            db.mark_fetch_error(
                conn, row["id"], new_status, attempts,
                iso(backoff_dt(attempts, now)), str(e),
            )
            results["blocked" if new_status == "blocked" else "retry"] += 1
            continue
        text = textutil.extract_text(html)
        content_hash = f"{textutil.simhash(text):016x}"
        reason = textutil.content_quality_reason(text, existing_hashes)
        if reason is None:
            db.mark_content_success(conn, row["id"], text, content_hash, iso(now), attempts)
            existing_hashes.append(content_hash)
            results["success"] += 1
        else:
            db.mark_content_bad(
                conn, row["id"], attempts, reason, iso(now), status_code, text[:500],
            )
            results["bad"] += 1
    conn.commit()
    return results


def cmd_ingest(args):
    conn = db.get_conn(args.db)
    for i, ticker in enumerate(args.tickers):
        try:
            result = ingest_ticker(
                conn, ticker, force=args.force, cooldown_hours=args.cooldown_hours,
                sleep_before=polite_delay() if i > 0 else 0.0,
            )
        except finviz.FetchError as e:
            print(f"{ticker}: finviz fetch failed ({e}), skipping")
            continue
        if result["skipped"]:
            print(f"{ticker}: skipped (fetched within {args.cooldown_hours}h cooldown, use --force)")
        else:
            print(f"{ticker}: {result['new_articles']} new / {result['total_news']} headlines")
    conn.close()
    return 0


def cmd_content(args):
    conn = db.get_conn(args.db)
    results = fetch_pending_content(conn, limit=args.limit)
    conn.close()
    print(f"content pass: {results}")
    return 0


def cmd_run(args):
    conn = db.get_conn(args.db)
    try:
        result = ingest_ticker(conn, args.ticker, force=args.force)
        if result["skipped"]:
            print(f"{args.ticker}: skipped (cooldown)")
        else:
            print(f"{args.ticker}: {result['new_articles']} new / {result['total_news']} headlines")
    except finviz.FetchError as e:
        print(f"{args.ticker}: finviz fetch failed ({e}), skipping ingest")
    results = fetch_pending_content(conn, limit=args.limit)
    conn.close()
    print(f"content pass: {results}")
    return 0


def cmd_watchlist(args):
    conn = db.get_conn(args.db)
    warn_if_hire_trigger_watchlist(DEFAULT_WATCHLIST)
    for i, ticker in enumerate(DEFAULT_WATCHLIST):
        try:
            result = ingest_ticker(conn, ticker, force=args.force,
                                   sleep_before=polite_delay() if i > 0 else 0.0)
        except finviz.FetchError as e:
            print(f"{ticker}: finviz fetch failed ({e}), skipping")
            continue
        if result["skipped"]:
            print(f"{ticker}: skipped (cooldown)")
        else:
            print(f"{ticker}: {result['new_articles']} new / {result['total_news']} headlines")
    results = fetch_pending_content(conn, limit=args.limit)
    conn.close()
    print(f"content pass: {results}")
    return 0


def cmd_status(args):
    conn = db.get_conn(args.db)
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
    parser.add_argument("--db", default=str(db.DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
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

"""Pure query functions behind the dashboard. Each returns plain lists of
dicts so they are unit-testable without Gradio and without pandas."""

from pathlib import Path

import compare_models
import db
import report
import sentiment

DEFAULT_LIMIT = 500


def _rows(cursor):
    return [dict(r) for r in cursor.fetchall()]


def tickers(conn):
    return [r["ticker"] for r in conn.execute(
        "SELECT DISTINCT ticker FROM articles ORDER BY ticker").fetchall()]


def models(conn):
    return [r["model"] for r in conn.execute(
        "SELECT DISTINCT model FROM sentiment_scores ORDER BY model").fetchall()]


def scrape_health(conn):
    out = []
    for t in tickers(conn):
        counts = {r["status"]: r["n"] for r in conn.execute(
            "SELECT status, COUNT(*) n FROM articles WHERE ticker=? GROUP BY status", (t,)).fetchall()}
        last = db.last_run_at(conn, t)
        out.append({"ticker": t, "pending": counts.get("pending", 0),
                    "success": counts.get("success", 0), "bad": counts.get("bad", 0),
                    "blocked": counts.get("blocked", 0), "total": sum(counts.values()),
                    "last_finviz_fetch": last})
    return out


def list_articles(conn, ticker=None, status=None, limit=DEFAULT_LIMIT):
    sql = """SELECT id, ticker, url_norm, headline, source, published_date, published_time,
                    status, attempts, next_retry_at, last_error,
                    CASE WHEN content IS NULL THEN 0 ELSE length(content) END AS content_chars
             FROM articles WHERE 1=1"""
    params = []
    if ticker:
        sql += " AND ticker=?"
        params.append(ticker.upper())
    if status:
        sql += " AND status=?"
        params.append(status)
    sql += " ORDER BY published_date DESC, id DESC LIMIT ?"
    params.append(limit)
    return _rows(conn.execute(sql, params))


def article_detail(conn, article_id):
    row = conn.execute(
        """SELECT id, ticker, url, url_norm, headline, source, published_date, published_time,
                  status, attempts, last_error, content, discovered_at
           FROM articles WHERE id=?""", (article_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["content_chars"] = len(d["content"]) if d["content"] else 0
    return d


def list_bad_content(conn, limit=DEFAULT_LIMIT):
    return _rows(conn.execute(
        """SELECT b.id, b.article_id, a.ticker, b.fetched_at, b.http_status, b.reason,
                  substr(b.raw_excerpt, 1, 200) AS raw_excerpt
           FROM bad_content b JOIN articles a ON a.id=b.article_id
           ORDER BY b.id DESC LIMIT ?""", (limit,)))


def list_rejected(conn, limit=DEFAULT_LIMIT):
    """Everything the pipeline refused: quality rejects (bad_content) and
    fetch failures (articles with status='blocked')."""
    rows = _rows(conn.execute(
        """SELECT 'content' AS kind, b.id, b.article_id, a.ticker, b.fetched_at,
                  b.http_status, b.reason, substr(b.raw_excerpt, 1, 200) AS detail
           FROM bad_content b JOIN articles a ON a.id=b.article_id
           ORDER BY b.id DESC LIMIT ?""", (limit,)))
    rows += _rows(conn.execute(
        """SELECT 'fetch' AS kind, NULL AS id, id AS article_id, ticker,
                  content_scraped_at AS fetched_at, NULL AS http_status,
                  last_error AS reason, substr(url_norm, 1, 200) AS detail
           FROM articles WHERE status='blocked' ORDER BY id DESC LIMIT ?""", (limit,)))
    return rows


def list_fundamentals(conn, ticker=None, limit=DEFAULT_LIMIT):
    sql = "SELECT id, ticker, scraped_at, current_price, target_price, analyst_rating FROM fundamentals WHERE 1=1"
    params = []
    if ticker:
        sql += " AND ticker=?"
        params.append(ticker.upper())
    sql += " ORDER BY scraped_at DESC, id DESC LIMIT ?"
    params.append(limit)
    return _rows(conn.execute(sql, params))


def list_clean_articles(conn, ticker=None, limit=DEFAULT_LIMIT):
    sql = """SELECT id, article_id, ticker, headline_clean, substr(text,1,200) AS text_preview,
                    text_source, substr(text_hash,1,12) AS text_hash12, published_at, cleaned_at
             FROM clean_articles WHERE 1=1"""
    params = []
    if ticker:
        sql += " AND ticker=?"
        params.append(ticker.upper())
    sql += " ORDER BY published_at DESC, id DESC LIMIT ?"
    params.append(limit)
    return _rows(conn.execute(sql, params))


def list_clean_runs(conn):
    return _rows(conn.execute(
        "SELECT id, cleaned_at, text_source, rows_in, rows_out FROM clean_runs ORDER BY id DESC"))


def list_scores(conn, ticker=None, model=None, limit=DEFAULT_LIMIT):
    sql = """SELECT s.clean_id, c.ticker, c.headline_clean, s.model, s.label, s.confidence,
                    s.scored_at, s.text_source
             FROM sentiment_scores s JOIN clean_articles c ON c.id=s.clean_id WHERE 1=1"""
    params = []
    if ticker:
        sql += " AND c.ticker=?"
        params.append(ticker.upper())
    if model:
        sql += " AND s.model=?"
        params.append(model)
    sql += " ORDER BY c.published_at DESC, s.clean_id DESC LIMIT ?"
    params.append(limit)
    return _rows(conn.execute(sql, params))


def coverage(conn):
    clean_total = conn.execute("SELECT COUNT(*) n FROM clean_articles").fetchone()["n"]
    out = []
    for m in models(conn):
        scored = conn.execute(
            "SELECT COUNT(*) n FROM sentiment_scores WHERE model=?", (m,)).fetchone()["n"]
        out.append({"model": m, "clean_articles": clean_total, "scored": scored,
                    "missing": clean_total - scored})
    return out


def label_distribution(conn, ticker, model):
    rows = report.fetch_scores(conn, ticker, model)
    return report.compute_breakdown(rows)


def disagreements(conn, ticker=None, limit=50):
    primary = sentiment.model_tag(compare_models.PRIMARY)
    secondary = sentiment.model_tag(compare_models.SECONDARY)
    rows = compare_models.fetch_shared(conn, primary, secondary, ticker=ticker)
    comp = compare_models.compute_comparison(rows)
    return comp["disagreements"][:limit]


def correctness_checks(conn):
    checks = []
    bad_labels = [r["label"] for r in conn.execute(
        "SELECT DISTINCT label FROM sentiment_scores WHERE label NOT IN ('negative','neutral','positive')")]
    checks.append({"check": "labels canonical", "ok": not bad_labels,
                   "detail": f"unexpected: {bad_labels}" if bad_labels else "all labels in canonical set"})
    pinned = {sentiment.model_tag(k) for k in sentiment.MODEL_CHOICES}
    bad_models = [r["model"] for r in conn.execute("SELECT DISTINCT model FROM sentiment_scores")]
    bad_models = [m for m in bad_models if m not in pinned]
    checks.append({"check": "model tags pinned", "ok": not bad_models,
                   "detail": f"unexpected: {bad_models}" if bad_models else f"all in {sorted(pinned)}"})
    total = conn.execute("SELECT COUNT(*) n FROM sentiment_scores").fetchone()["n"]
    distinct = conn.execute(
        "SELECT COUNT(*) n FROM (SELECT DISTINCT clean_id, model FROM sentiment_scores)").fetchone()["n"]
    checks.append({"check": "no duplicate (clean_id, model) scores", "ok": total == distinct,
                   "detail": f"{total} rows, {distinct} distinct"})
    orphan = conn.execute(
        """SELECT COUNT(*) n FROM sentiment_scores s
           WHERE NOT EXISTS (SELECT 1 FROM clean_articles c WHERE c.id=s.clean_id)""").fetchone()["n"]
    checks.append({"check": "no orphan scores", "ok": orphan == 0, "detail": f"{orphan} orphans"})
    for row in coverage(conn):
        checks.append({"check": f"coverage {row['model']}", "ok": row["missing"] == 0,
                       "detail": f"{row['scored']}/{row['clean_articles']} scored, {row['missing']} missing"})
    for m in models(conn):
        sources = db.distinct_text_sources(conn, model=m)
        checks.append({"check": f"single TEXT_SOURCE for {m}", "ok": len(sources) <= 1,
                       "detail": f"mixed: {sources}" if len(sources) > 1 else f"{sources[0] if sources else 'none'}"})
    return checks


def list_reports(reports_dir):
    p = Path(reports_dir)
    if not p.is_dir():
        return []
    return [{"name": f.name, "path": str(f)} for f in sorted(p.iterdir()) if f.is_file()]

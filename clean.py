#!/usr/bin/env python3
"""Part 2: Clean & normalize (clean.py).

Rebuilds clean_articles from articles, idempotently, and prints a summary:
rows in, rows out, and counts per filter reason (too_short, duplicate).

CLI: python clean.py [--db PATH] [--text-source headline|content_first]
"""

import argparse
import hashlib
import html
import os
import re
import sys
import unicodedata

import db
from util import finviz_published_utc, iso, utcnow

MIN_TEXT_CHARS = 10
VALID_TEXT_SOURCES = ("headline", "content_first")
TEXT_SOURCE = os.environ.get("TEXT_SOURCE", "headline").strip().lower()

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_SOCIAL_HANDLE_RE = re.compile(r"^@[\w.]{2,}$")
BOILERPLATE_PREFIXES = (
    "advertisement",
    "read more",
    "share this",
    "related coverage",
    "this is a paid press release",
    "contact the press release distributor",
)
_MIN_READ_RE = re.compile(r"^\d+\s*min read$", re.IGNORECASE)


def clean_text(raw):
    """HTML-unescape + NFKC, strip control chars, drop URLs/emails and
    boilerplate lines, collapse whitespace. Original casing is preserved."""
    if not raw:
        return ""
    text = html.unescape(str(raw))
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_RE.sub("", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _SOCIAL_HANDLE_RE.match(stripped):
            continue
        lowered = stripped.lower()
        if any(lowered.startswith(prefix) for prefix in BOILERPLATE_PREFIXES):
            continue
        if _MIN_READ_RE.match(stripped):
            continue
        lines.append(_HORIZONTAL_WS_RE.sub(" ", stripped))
    return "\n".join(line for line in lines if line)


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _earlier(a, b):
    if a is None:
        return False
    if b is None:
        return True
    return a < b


def build_clean_articles(conn, text_source=TEXT_SOURCE, min_chars=MIN_TEXT_CHARS, now=None):
    if text_source not in VALID_TEXT_SOURCES:
        raise ValueError(f"text_source must be one of {VALID_TEXT_SOURCES}, got {text_source!r}")
    cleaned_at = iso(now or utcnow())
    rows = conn.execute("SELECT * FROM articles ORDER BY id").fetchall()
    reasons = {"too_short": 0, "duplicate": 0}
    candidates = []
    for row in rows:
        headline_clean = clean_text(row["headline"])
        content_clean = None
        if row["status"] == "success" and row["content"]:
            content_clean = clean_text(row["content"])
        if text_source == "content_first" and content_clean:
            text = content_clean
        else:
            text = headline_clean
        if len(text) < min_chars:
            reasons["too_short"] += 1
            continue
        candidates.append({
            "article_id": row["id"],
            "ticker": (row["ticker"] or "").strip().upper(),
            "source": (row["source"] or "").strip() or None,
            "url_norm": row["url_norm"],
            "published_at": finviz_published_utc(row["published_date"], row["published_time"]),
            "headline_clean": headline_clean,
            "content_clean": content_clean,
            "text": text,
            "text_hash": text_hash(text),
        })
    best = {}
    for cand in candidates:
        h = cand["text_hash"]
        if h in best:
            reasons["duplicate"] += 1
            if _earlier(cand["published_at"], best[h]["published_at"]):
                best[h] = cand
        else:
            best[h] = cand
    kept = sorted(best.values(), key=lambda c: (c["published_at"] or "", c["article_id"]))
    # Rebuild in place: keep existing ids so sentiment_scores.clean_id FKs stay
    # valid (PRAGMA foreign_keys=ON would reject a plain DELETE + reinsert).
    existing = {
        row["article_id"]: row["id"]
        for row in conn.execute("SELECT id, article_id FROM clean_articles").fetchall()
    }
    for cand in kept:
        values = {**cand, "text_source": text_source, "cleaned_at": cleaned_at}
        if cand["article_id"] in existing:
            conn.execute(
                """UPDATE clean_articles SET ticker=:ticker, source=:source, url_norm=:url_norm,
                   published_at=:published_at, headline_clean=:headline_clean,
                   content_clean=:content_clean, text=:text, text_hash=:text_hash,
                   text_source=:text_source, cleaned_at=:cleaned_at WHERE id=:id""",
                {**values, "id": existing[cand["article_id"]]},
            )
        else:
            conn.execute(
                """INSERT INTO clean_articles
                   (article_id, ticker, source, url_norm, published_at, headline_clean,
                    content_clean, text, text_hash, text_source, cleaned_at)
                   VALUES (:article_id, :ticker, :source, :url_norm, :published_at, :headline_clean,
                           :content_clean, :text, :text_hash, :text_source, :cleaned_at)""",
                values,
            )
    conn.execute(
        "INSERT INTO clean_runs (cleaned_at, text_source, rows_in, rows_out) VALUES (?, ?, ?, ?)",
        (cleaned_at, text_source, len(rows), len(kept)),
    )
    conn.commit()
    return {"rows_in": len(rows), "rows_out": len(kept), "reasons": reasons, "text_source": text_source}


def cmd_clean(args):
    conn = db.get_conn(args.db)
    summary = build_clean_articles(conn, text_source=args.text_source)
    conn.close()
    print(f"rows in:  {summary['rows_in']}")
    print(f"rows out: {summary['rows_out']}")
    for reason, count in summary["reasons"].items():
        print(f"{reason}: {count}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="clean.py",
        description="Part 2: rebuild clean_articles from articles (idempotent)",
    )
    parser.add_argument("--db", default=str(db.DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
    parser.add_argument(
        "--text-source", default=TEXT_SOURCE, choices=VALID_TEXT_SOURCES,
        help="scoring input: headline (default) or content_first (env TEXT_SOURCE)",
    )
    parser.set_defaults(func=cmd_clean)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

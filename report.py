#!/usr/bin/env python3
"""Part 4: Report & charts (report.py).

Per-ticker one-page report from sentiment_scores + clean_articles +
fundamentals. Read-only against the scoring tables.

CLI: python report.py --ticker SLGL [--model cardiffnlp] [--out reports/]
     python report.py --watchlist [--model cardiffnlp] [--out reports/]
"""

import argparse
import sys
import time
from pathlib import Path

import db
import scrape
import sentiment
from util import md_escape, utcnow

LABEL_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
LABEL_ORDER = ("negative", "neutral", "positive")
DEFAULT_OUT = Path(__file__).resolve().parent / "reports"
BIAS_NOTE = (
    "Bias note: finviz per-ticker news skews toward press releases and "
    "promotional coverage (especially for small biotechs like SLGL), so "
    "sentiment leans positive. Stated, not hidden."
)
# Phase 3 hire trigger (named): CPU time per report beyond this many seconds
# is the bottleneck signal that the reporting stage needs more compute.
HIRE_TRIGGER_REPORT_CPU_BUDGET_S = 60.0


def resolve_model(model_arg):
    if model_arg in sentiment.MODEL_CHOICES:
        return sentiment.model_tag(model_arg)
    return model_arg


def fetch_scores(conn, ticker, model):
    return conn.execute(
        """SELECT s.clean_id, s.label, s.confidence, c.ticker, c.published_at,
                  c.headline_clean, c.source
           FROM sentiment_scores s JOIN clean_articles c ON c.id = s.clean_id
           WHERE s.model = ? AND c.ticker = ?
           ORDER BY c.published_at, c.id""",
        (model, ticker),
    ).fetchall()


def fetch_fundamentals(conn, ticker):
    return conn.execute(
        """SELECT analyst_rating, target_price, current_price, scraped_at FROM fundamentals
           WHERE ticker = ? ORDER BY scraped_at DESC, id DESC LIMIT 1""",
        (ticker,),
    ).fetchone()


def compute_breakdown(rows):
    total = len(rows)
    counts = dict.fromkeys(LABEL_ORDER, 0)
    conf_sum = 0.0
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
        conf_sum += row["confidence"]
    return {
        "total": total,
        "counts": counts,
        "pct": {label: (counts[label] / total * 100 if total else 0.0) for label in LABEL_ORDER},
        "mean_confidence": (conf_sum / total) if total else 0.0,
    }


def compute_daily(rows):
    days = {}
    for row in rows:
        if not row["published_at"]:
            continue
        day = row["published_at"][:10]
        days.setdefault(day, []).append(LABEL_SCORE[row["label"]])
    return {day: sum(vals) / len(vals) for day, vals in sorted(days.items())}


def compute_fundamentals_split(rows, fund):
    if fund is None:
        return None
    by_rating = {}
    for row in rows:
        rating = fund["analyst_rating"] or "unknown"
        by_rating.setdefault(rating, dict.fromkeys(LABEL_ORDER, 0))
        by_rating[rating][row["label"]] += 1
    if fund["target_price"] is not None and fund["current_price"]:
        upside = fund["target_price"] > fund["current_price"]
        price_view = "upside" if upside else "downside/equal"
    else:
        price_view = None
    return {
        "analyst_rating": fund["analyst_rating"],
        "current_price": fund["current_price"],
        "target_price": fund["target_price"],
        "price_view": price_view,
        "scraped_at": fund["scraped_at"],
        "by_rating": by_rating,
    }


def top_headlines(rows, label, n=3):
    picked = [r for r in rows if r["label"] == label]
    picked.sort(key=lambda r: r["confidence"], reverse=True)
    return [
        {"headline": r["headline_clean"], "confidence": r["confidence"],
         "published_at": r["published_at"], "source": r["source"]}
        for r in picked[:n]
    ]


def compute_report(conn, ticker, model):
    rows = fetch_scores(conn, ticker, model)
    fund = fetch_fundamentals(conn, ticker)
    return {
        "ticker": ticker,
        "model": model,
        "breakdown": compute_breakdown(rows),
        "daily": compute_daily(rows),
        "fundamentals": compute_fundamentals_split(rows, fund),
        "top": {label: top_headlines(rows, label) for label in LABEL_ORDER},
        "bias_note": BIAS_NOTE,
    }


def render_markdown(rep, date_str):
    bd = rep["breakdown"]
    lines = [
        f"# {rep['ticker']} sentiment report ({date_str})",
        f"model: `{rep['model']}` — {bd['total']} scored texts",
        "",
        "## Sentiment breakdown",
        "",
        "| label | count | pct |",
        "| --- | --- | --- |",
    ]
    for label in LABEL_ORDER:
        lines.append(f"| {label} | {bd['counts'][label]} | {bd['pct'][label]:.1f}% |")
    lines += [
        "", f"mean confidence: {bd['mean_confidence']:.3f}", "",
        "## Sentiment over time (daily mean score, UTC)", "",
    ]
    if rep["daily"]:
        lines.append("| date | mean score |")
        lines.append("| --- | --- |")
        for day, score in rep["daily"].items():
            lines.append(f"| {day} | {score:+.3f} |")
    else:
        lines.append("_no dated rows_")
    lines += ["", "## Sentiment vs fundamentals", ""]
    fund = rep["fundamentals"]
    if fund is None:
        lines.append("_no fundamentals scraped for this ticker — section skipped_")
    else:
        lines.append(
            f"analyst rating: {fund['analyst_rating'] or 'n/a'}; "
            f"price {fund['current_price']} vs target {fund['target_price']}"
            + (f" ({fund['price_view']})" if fund["price_view"] else "")
        )
        lines += ["", "| rating | negative | neutral | positive |", "| --- | --- | --- | --- |"]
        for rating, counts in fund["by_rating"].items():
            lines.append(f"| {rating} | {counts['negative']} | {counts['neutral']} | {counts['positive']} |")
    for label in LABEL_ORDER:
        lines += ["", f"## Top {label} headlines", ""]
        if rep["top"][label]:
            lines.append("| headline | confidence | published_at | source |")
            lines.append("| --- | --- | --- | --- |")
            for item in rep["top"][label]:
                lines.append(
                    f"| {md_escape(item['headline'])} | {item['confidence']:.3f} | "
                    f"{md_escape(item['published_at']) or 'n/a'} | {md_escape(item['source']) or 'n/a'} |"
                )
        else:
            lines.append("_none_")
    lines += ["", "## Bias note", "", rep["bias_note"], ""]
    return "\n".join(lines)


def render_charts(rep, out_dir, ticker, date_str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    bd = rep["breakdown"]

    fig, ax = plt.subplots()
    ax.bar(LABEL_ORDER, [bd["counts"][label] for label in LABEL_ORDER])
    ax.set_title(f"{ticker} sentiment breakdown ({rep['model']})")
    p = out_dir / f"{ticker}_{date_str}_breakdown.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots()
    days = list(rep["daily"])
    ax.plot(days, [rep["daily"][d] for d in days], marker="o")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_title(f"{ticker} daily mean sentiment (UTC)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    p = out_dir / f"{ticker}_{date_str}_timeline.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    if rep["fundamentals"]:
        fig, ax = plt.subplots()
        ratings = list(rep["fundamentals"]["by_rating"])
        bottoms = [0] * len(ratings)
        for label in LABEL_ORDER:
            vals = [rep["fundamentals"]["by_rating"][r][label] for r in ratings]
            ax.bar(ratings, vals, bottom=bottoms, label=label)
            bottoms = [b + v for b, v in zip(bottoms, vals)]
        ax.legend()
        ax.set_title(f"{ticker} sentiment by analyst rating")
        p = out_dir / f"{ticker}_{date_str}_vs_fundamentals.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    return paths


def cmd_report(args):
    model = resolve_model(args.model)
    tickers = scrape.DEFAULT_WATCHLIST if args.watchlist else [args.ticker]
    if args.watchlist:
        scrape.warn_if_hire_trigger_watchlist(tickers)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_str = utcnow().date().isoformat()
    conn = db.get_conn(args.db)
    empty_tickers = []
    for ticker in tickers:
        ticker = ticker.upper()
        t0 = time.perf_counter()
        rep = compute_report(conn, ticker, model)
        md = render_markdown(rep, date_str)
        md_path = out_dir / f"{ticker}_{date_str}.md"
        md_path.write_text(md, encoding="utf-8")
        try:
            charts = render_charts(rep, out_dir, ticker, date_str)
        except ImportError:
            print(f"{ticker}: matplotlib not installed, skipping charts")
            charts = []
        bd = rep["breakdown"]
        print(f"{ticker}: {bd['total']} scored | " +
              " ".join(f"{label} {bd['pct'][label]:.0f}%" for label in LABEL_ORDER) +
              f" | mean conf {bd['mean_confidence']:.3f}")
        for label in LABEL_ORDER:
            for item in rep["top"][label][:1]:
                print(f"  top {label}: {item['headline']} ({item['confidence']:.2f})")
        print(f"  report: {md_path}" + (f" + {len(charts)} charts" if charts else ""))
        cpu_s = time.perf_counter() - t0
        print(f"  cpu time: {cpu_s:.1f}s")
        if cpu_s > HIRE_TRIGGER_REPORT_CPU_BUDGET_S:
            print(f"  HIRE TRIGGER hit: cpu time {cpu_s:.1f}s exceeds "
                  f"REPORT_CPU_BUDGET_S={HIRE_TRIGGER_REPORT_CPU_BUDGET_S:.0f} — "
                  "CPU time per report is the bottleneck")
        if bd["total"] == 0:
            empty_tickers.append(ticker)
            print(f"  warning: no scores yet for {ticker}")
    conn.close()
    if args.watchlist:
        return 1 if len(empty_tickers) == len(tickers) else 0
    return 1 if empty_tickers else 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="report.py",
        description="Part 4: per-ticker sentiment report (markdown + charts)",
    )
    parser.add_argument("--db", default=str(db.DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
    parser.add_argument("--model", default=sentiment.DEFAULT_MODEL,
                        help="model key or full model@revision tag (default: cardiffnlp)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="report output dir (default: reports/)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ticker", help="report for one ticker, e.g. SLGL")
    group.add_argument("--watchlist", action="store_true", help="report for the default watchlist")
    parser.set_defaults(func=cmd_report)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

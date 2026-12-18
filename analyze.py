#!/usr/bin/env python3
"""Part 6: CLI entry point (analyze.py).

One command runs the whole pipeline in order:
ingest -> content -> clean -> score -> report.
Thin orchestrator only: all logic stays in the Part 1-5 modules.

CLI: python analyze.py SLGL [--force] [--limit 20] [--model cardiffnlp]
                          [--stages clean,score]
     python analyze.py --watchlist
     python analyze.py status
"""

import argparse
import importlib
import sys
import time

import db
import scrape
from util import utcnow

STAGES = ("ingest", "content", "clean", "score", "report")
STAGE_MODULE = {"ingest": "scrape", "content": "scrape", "clean": "clean",
                "score": "sentiment", "report": "report"}
DEFAULT_LIMIT = 20


def stage_argv(stage, args, tickers):
    base = ["--db", args.db]
    if stage == "ingest":
        argv = [*base, "ingest", *tickers]
        if args.force:
            argv.append("--force")
        return argv
    if stage == "content":
        return [*base, "content", "--limit", str(args.limit)]
    if stage == "clean":
        return base[:]
    if stage == "score":
        argv = [*base, "--model", args.model]
        if not args.watchlist:
            argv += ["--ticker", tickers[0]]
        return argv
    if stage == "report":
        argv = [*base, "--model", args.model]
        if args.watchlist:
            argv.append("--watchlist")
        else:
            argv += ["--ticker", tickers[0]]
        return argv
    raise ValueError(f"unknown stage {stage!r}")


def cmd_run(args):
    tickers = [t.upper() for t in (scrape.DEFAULT_WATCHLIST if args.watchlist else [args.ticker])]
    if args.watchlist:
        scrape.warn_if_hire_trigger_watchlist(tickers)
    stages = [s.strip() for s in args.stages.split(",")] if args.stages else list(STAGES)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        print(f"unknown stage(s): {', '.join(unknown)}; choose from {', '.join(STAGES)}")
        return 2
    total_start = time.perf_counter()
    for i, stage in enumerate(stages, 1):
        print(f"==> [{i}/{len(stages)}] {stage}")
        stage_start = time.perf_counter()
        module = importlib.import_module(STAGE_MODULE[stage])
        rc = module.main(stage_argv(stage, args, tickers))
        elapsed = time.perf_counter() - stage_start
        print(f"<== {stage} done in {elapsed:.1f}s")
        if rc != 0:
            print(f"stage '{stage}' failed (rc={rc}); stopping chain "
                  "(earlier stages kept their committed work)")
            return rc
    total = time.perf_counter() - total_start
    print(f"total pipeline time: {total:.1f}s over {len(stages)} stages")
    date_str = utcnow().date().isoformat()
    if "report" in stages:
        for ticker in tickers:
            print(f"report: reports/{ticker}_{date_str}.md (+ PNG charts if matplotlib installed)")
    return 0


def cmd_status(args):
    conn = db.get_conn(args.db)
    rows = conn.execute(
        "SELECT status, COUNT(*) AS n FROM articles GROUP BY status ORDER BY status"
    ).fetchall()
    print("articles by status:")
    for row in rows:
        print(f"  {row['status']:<8} {row['n']}")
    clean_n = conn.execute("SELECT COUNT(*) n FROM clean_articles").fetchone()["n"]
    print(f"clean_articles: {clean_n}")
    scores = conn.execute(
        "SELECT model, COUNT(*) AS n FROM sentiment_scores GROUP BY model ORDER BY model"
    ).fetchall()
    print("sentiment_scores by model:")
    for row in scores:
        print(f"  {row['model']:<20} {row['n']}")
    conn.close()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="analyze.py",
        description="Part 6: run the whole pipeline (ingest -> content -> clean -> score -> report)",
    )
    parser.add_argument("--db", default=str(db.DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
    parser.add_argument("ticker", nargs="?", help="e.g. SLGL (omit with --watchlist); 'status' for DB health check")
    parser.add_argument("--watchlist", action="store_true", help="run over the default watchlist")
    parser.add_argument("--force", action="store_true", help="bypass the finviz cooldown")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="cap content-fetch rows this run")
    parser.add_argument("--model", default="cardiffnlp", help="scoring model key (Part 3)")
    parser.add_argument("--stages", help="comma-separated subset, e.g. clean,score")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.ticker == "status":
        return cmd_status(args)
    if not args.watchlist and not args.ticker:
        print("error: provide a TICKER or --watchlist (or 'status')")
        return 2
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Part 5: Model comparison (compare_models.py).

Compares cardiffnlp vs distilbert scores already in sentiment_scores
(read-only; never scores anything itself): coverage, agreement rate,
3x2 confusion matrix, per-model stats, and the disagreement table.

CLI: python compare_models.py [--sample N] [--ticker SLGL] [--out reports/]
"""

import argparse
import random
import sys
from pathlib import Path

import db
from report import LABEL_ORDER, LABEL_SCORE
from sentiment import model_tag
from util import md_escape, utcnow

PRIMARY = "cardiffnlp"
SECONDARY = "distilbert"
DEFAULT_OUT = Path(__file__).resolve().parent / "reports"
SAMPLE_SEED = 0


def fetch_shared(conn, primary, secondary, ticker=None):
    sql = """SELECT p.clean_id, p.label AS primary_label, p.confidence AS primary_conf,
                    s.label AS secondary_label, s.confidence AS secondary_conf,
                    c.ticker, c.published_at, c.headline_clean
             FROM sentiment_scores p
             JOIN sentiment_scores s ON s.clean_id = p.clean_id AND s.model = ?
             JOIN clean_articles c ON c.id = p.clean_id
             WHERE p.model = ?"""
    params = [secondary, primary]
    if ticker:
        sql += " AND c.ticker = ?"
        params.append(ticker.upper())
    sql += " ORDER BY c.published_at, p.clean_id"
    return conn.execute(sql, params).fetchall()


def fetch_coverage(conn, primary, secondary):
    total = conn.execute("SELECT COUNT(*) n FROM clean_articles").fetchone()["n"]
    both = conn.execute(
        """SELECT COUNT(*) n FROM sentiment_scores p
           JOIN sentiment_scores s ON s.clean_id = p.clean_id AND s.model = ?
           WHERE p.model = ?""",
        (secondary, primary),
    ).fetchone()["n"]
    only_primary = conn.execute(
        "SELECT COUNT(*) n FROM sentiment_scores p WHERE p.model = ? AND NOT EXISTS "
        "(SELECT 1 FROM sentiment_scores s WHERE s.clean_id = p.clean_id AND s.model = ?)",
        (primary, secondary),
    ).fetchone()["n"]
    only_secondary = conn.execute(
        "SELECT COUNT(*) n FROM sentiment_scores s WHERE s.model = ? AND NOT EXISTS "
        "(SELECT 1 FROM sentiment_scores p WHERE p.clean_id = s.clean_id AND p.model = ?)",
        (secondary, primary),
    ).fetchone()["n"]
    return {"clean_total": total, "both": both,
            "only_primary": only_primary, "only_secondary": only_secondary}


def compute_comparison(rows):
    n = len(rows)
    agree = sum(1 for r in rows if r["primary_label"] == r["secondary_label"])
    strong = sum(
        1 for r in rows
        if abs(LABEL_SCORE[r["primary_label"]] - LABEL_SCORE[r["secondary_label"]]) == 2
    )
    secondary_cols = [lbl for lbl in LABEL_ORDER if any(r["secondary_label"] == lbl for r in rows)]
    confusion = {p: dict.fromkeys(secondary_cols, 0) for p in LABEL_ORDER}
    for r in rows:
        confusion[r["primary_label"]][r["secondary_label"]] += 1
    stats = {}
    for key, label_col, conf_col in (("primary", "primary_label", "primary_conf"),
                                     ("secondary", "secondary_label", "secondary_conf")):
        dist = dict.fromkeys(LABEL_ORDER, 0)
        for r in rows:
            dist[r[label_col]] += 1
        stats[key] = {
            "mean_confidence": (sum(r[conf_col] for r in rows) / n) if n else 0.0,
            "distribution": dist,
        }
    disagreements = []
    for r in rows:
        delta = LABEL_SCORE[r["primary_label"]] - LABEL_SCORE[r["secondary_label"]]
        if delta != 0:
            disagreements.append({
                "clean_id": r["clean_id"], "ticker": r["ticker"],
                "published_at": r["published_at"], "headline": r["headline_clean"],
                "primary_label": r["primary_label"], "primary_conf": r["primary_conf"],
                "secondary_label": r["secondary_label"], "secondary_conf": r["secondary_conf"],
                "delta": delta,
                "conf_gap": abs(r["primary_conf"] - r["secondary_conf"]),
            })
    disagreements.sort(key=lambda d: (-abs(d["delta"]), -d["conf_gap"], d["clean_id"]))
    return {
        "n": n,
        "agreement_rate": (agree / n) if n else 0.0,
        "strong_disagreement_rate": (strong / n) if n else 0.0,
        "confusion": confusion,
        "confusion_cols": secondary_cols,
        "stats": stats,
        "disagreements": disagreements,
    }


def render_markdown(comp, coverage, date_str, primary, secondary):
    lines = [
        f"# Model comparison ({date_str})",
        f"primary: `{primary}` vs secondary: `{secondary}`",
        "",
        "## Coverage",
        "",
        f"- clean_articles rows: {coverage['clean_total']}",
        f"- scored by both models: {coverage['both']}",
        f"- only {primary}: {coverage['only_primary']} (run `sentiment.py --model {PRIMARY}` to fill)",
        f"- only {secondary}: {coverage['only_secondary']} (run `sentiment.py --model {SECONDARY}` to fill)",
        "",
        "## Agreement",
        "",
        f"- shared rows compared: {comp['n']}",
        f"- agreement rate: {comp['agreement_rate'] * 100:.1f}%",
        f"- strong disagreement (positive vs negative): {comp['strong_disagreement_rate'] * 100:.1f}%",
        "",
        "## Confusion matrix (rows = primary, cols = secondary)",
        "",
        "| primary \\ secondary | " + " | ".join(comp["confusion_cols"]) + " |",
        "| --- | " + " | ".join("---" for _ in comp["confusion_cols"]) + " |",
    ]
    for p in LABEL_ORDER:
        lines.append(f"| {p} | " + " | ".join(str(comp["confusion"][p][c]) for c in comp["confusion_cols"]) + " |")
    for key, title in (("primary", "Primary"), ("secondary", "Secondary")):
        st = comp["stats"][key]
        lines += ["", f"## {title} stats", "",
                  f"mean confidence: {st['mean_confidence']:.3f}", "",
                  "| label | count |", "| --- | --- |"]
        for label in LABEL_ORDER:
            lines.append(f"| {label} | {st['distribution'][label]} |")
    lines += ["", "## Disagreements (sorted by |delta|, then confidence gap)", "",
              "| clean_id | ticker | published_at | headline | primary | conf | secondary | conf | delta |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for d in comp["disagreements"]:
        lines.append(
            f"| {d['clean_id']} | {d['ticker']} | {md_escape(d['published_at']) or 'n/a'} | {md_escape(d['headline'])} "
            f"| {d['primary_label']} | {d['primary_conf']:.2f} | "
            f"{d['secondary_label']} | {d['secondary_conf']:.2f} | {d['delta']:+.0f} |"
        )
    if not comp["disagreements"]:
        lines.append("_no disagreements_")
    lines.append("")
    return "\n".join(lines)


def render_confusion_png(comp, out_dir, date_str, primary, secondary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = comp["confusion_cols"]
    matrix = [[comp["confusion"][p][c] for c in cols] for p in LABEL_ORDER]
    fig, ax = plt.subplots()
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(LABEL_ORDER)), LABEL_ORDER)
    ax.set_xlabel(secondary)
    ax.set_ylabel(primary)
    ax.set_title(f"Confusion matrix ({len(LABEL_ORDER)}x{len(cols)})")
    for i, p in enumerate(LABEL_ORDER):
        for j, c in enumerate(cols):
            ax.text(j, i, matrix[i][j], ha="center", va="center")
    fig.colorbar(im)
    p = out_dir / f"model_comparison_{date_str}_confusion.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def cmd_compare(args):
    primary = model_tag(PRIMARY)
    secondary = model_tag(SECONDARY)
    conn = db.get_conn(args.db)
    for m in (primary, secondary):
        sources = db.distinct_text_sources(conn, model=m)
        if len(sources) > 1:
            print(f"warning: scores for {m} span multiple TEXT_SOURCE values "
                  f"({', '.join(sources)}); comparisons may not be apples-to-apples")
    coverage = fetch_coverage(conn, primary, secondary)
    rows = fetch_shared(conn, primary, secondary, ticker=args.ticker)
    if args.sample is not None and args.sample < len(rows):
        rows = random.Random(SAMPLE_SEED).sample(rows, args.sample)
    comp = compute_comparison(rows)
    conn.close()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_str = utcnow().date().isoformat()
    md_path = out_dir / f"model_comparison_{date_str}.md"
    md_path.write_text(render_markdown(comp, coverage, date_str, primary, secondary), encoding="utf-8")
    try:
        png = render_confusion_png(comp, out_dir, date_str, primary, secondary)
        print(f"confusion matrix: {png}")
    except ImportError:
        print("matplotlib not installed, skipping confusion PNG")
    print(f"{primary} vs {secondary}: {comp['n']} shared rows, "
          f"agreement {comp['agreement_rate'] * 100:.1f}%, "
          f"strong disagreement {comp['strong_disagreement_rate'] * 100:.1f}%")
    print(f"report: {md_path}")
    for d in comp["disagreements"][:10]:
        print(
            f"  {d['ticker']} [{d['primary_label']}->{d['secondary_label']}, "
            f"delta {d['delta']:+.0f}] {d['headline']}"
        )
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="compare_models.py",
        description="Part 5: cardiffnlp vs distilbert disagreement report (read-only)",
    )
    parser.add_argument("--db", default=str(db.DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
    parser.add_argument("--sample", type=int, default=None,
                        help="compare a deterministic seeded sample of N shared rows (default: all)")
    parser.add_argument("--ticker", help="restrict to one ticker")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="report output dir (default: reports/)")
    parser.set_defaults(func=cmd_compare)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Part 5: Model comparison (compare_models.py).

Compares cardiffnlp vs distilbert scores already in sentiment_scores
(read-only; never scores anything itself): coverage, agreement rate,
3x2 confusion matrix, per-model stats, and the disagreement table. With
--labels, evaluates cardiffnlp, finbert, and distilbert against the same
human-labelled rows.

CLI: python compare_models.py [--sample N] [--ticker SLGL] [--out reports/]
     python compare_models.py --labels labels.csv [--ticker SLGL] [--out reports/]
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import db
from report import LABEL_ORDER, LABEL_SCORE
from sentiment import MODEL_CHOICES, model_tag
from util import md_escape, utcnow

PRIMARY = "cardiffnlp"
SECONDARY = "distilbert"
EVALUATION_MODELS = tuple(MODEL_CHOICES)
MODEL_ROLES = {
    "cardiffnlp": "general social media",
    "finbert": "financial domain",
    "distilbert": "general-purpose SST-2 baseline",
}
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


def load_human_labels(path):
    labels = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"clean_id", "label"}.issubset(reader.fieldnames):
            raise ValueError("label CSV must contain clean_id and label columns")
        for line_number, row in enumerate(reader, start=2):
            try:
                clean_id = int((row["clean_id"] or "").strip())
            except ValueError:
                raise ValueError(f"line {line_number}: clean_id must be an integer") from None
            if clean_id <= 0:
                raise ValueError(f"line {line_number}: clean_id must be positive")
            label = (row["label"] or "").strip().lower()
            if label not in LABEL_ORDER:
                raise ValueError(f"line {line_number}: label must be one of {LABEL_ORDER}")
            if clean_id in labels:
                raise ValueError(f"line {line_number}: duplicate clean_id {clean_id}")
            labels[clean_id] = label
    if not labels:
        raise ValueError("label CSV contains no rows")
    return labels


def fetch_labelled_scores(conn, labels, model_keys=EVALUATION_MODELS, ticker=None):
    model_tags = {key: model_tag(key) for key in model_keys}
    tag_to_key = {tag: key for key, tag in model_tags.items()}
    clean_rows = {}
    label_ids = sorted(labels)
    for start in range(0, len(label_ids), 500):
        chunk = label_ids[start:start + 500]
        id_placeholders = ",".join("?" for _ in chunk)
        model_placeholders = ",".join("?" for _ in model_tags)
        sql = f"""SELECT c.id AS clean_id, c.ticker, c.published_at, c.headline_clean,
                         c.text_source, s.model, s.label AS predicted_label,
                         s.confidence AS predicted_conf
                  FROM clean_articles c
                  LEFT JOIN sentiment_scores s ON s.clean_id = c.id
                    AND s.text_source = c.text_source
                    AND s.model IN ({model_placeholders})
                  WHERE c.id IN ({id_placeholders})
                  ORDER BY c.published_at, c.id"""
        params = [*model_tags.values(), *chunk]
        for row in conn.execute(sql, params):
            clean_id = row["clean_id"]
            entry = clean_rows.setdefault(clean_id, {
                "clean_id": clean_id,
                "ticker": row["ticker"],
                "published_at": row["published_at"],
                "headline": row["headline_clean"],
                "text_source": row["text_source"],
                "human_label": labels[clean_id],
                "scores": {},
            })
            if row["model"] is not None:
                entry["scores"][tag_to_key[row["model"]]] = {
                    "label": row["predicted_label"],
                    "confidence": row["predicted_conf"],
                }
    unknown_ids = sorted(set(labels) - set(clean_rows))
    eligible = [
        row for row in clean_rows.values()
        if not ticker or row["ticker"] == ticker.upper()
    ]
    eligible.sort(key=lambda row: (row["published_at"] or "", row["clean_id"]))
    rows = [
        row for row in eligible
        if all(key in row["scores"] for key in model_keys)
    ]
    coverage = {
        "labelled": len(eligible),
        "evaluated": len(rows),
        "unknown_ids": unknown_ids,
        "missing": {
            key: sum(key not in row["scores"] for row in eligible)
            for key in model_keys
        },
        "text_sources": sorted({row["text_source"] for row in rows}),
    }
    return rows, coverage


def compute_evaluation(rows, model_keys=EVALUATION_MODELS):
    results = {}
    n = len(rows)
    for key in model_keys:
        confusion = {actual: dict.fromkeys(LABEL_ORDER, 0) for actual in LABEL_ORDER}
        support = dict.fromkeys(LABEL_ORDER, 0)
        predicted_totals = dict.fromkeys(LABEL_ORDER, 0)
        correct = 0
        confidence_total = 0.0
        for row in rows:
            actual = row["human_label"]
            score = row["scores"][key]
            predicted = score["label"]
            confusion[actual][predicted] += 1
            support[actual] += 1
            predicted_totals[predicted] += 1
            correct += actual == predicted
            confidence_total += score["confidence"]
        per_label = {}
        for label in LABEL_ORDER:
            true_positive = confusion[label][label]
            precision = true_positive / predicted_totals[label] if predicted_totals[label] else 0.0
            recall = true_positive / support[label] if support[label] else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            per_label[label] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support[label],
            }
        macro_labels = [
            label for label in LABEL_ORDER
            if support[label] or predicted_totals[label]
        ]
        macro_f1 = (
            sum(per_label[label]["f1"] for label in macro_labels) / len(macro_labels)
            if macro_labels else 0.0
        )
        results[key] = {
            "n": n,
            "accuracy": correct / n if n else 0.0,
            "macro_f1": macro_f1,
            "mean_confidence": confidence_total / n if n else 0.0,
            "per_label": per_label,
            "confusion": confusion,
        }
    return results


def render_evaluation_markdown(comp, coverage, date_str, model_keys=EVALUATION_MODELS):
    tags = ", ".join(f"`{model_tag(key)}`" for key in model_keys)
    missing = ", ".join(f"{key}={coverage['missing'][key]}" for key in model_keys)
    unknown = ", ".join(str(clean_id) for clean_id in coverage["unknown_ids"]) or "none"
    sources = ", ".join(coverage["text_sources"]) or "none"
    lines = [
        f"# Human-labelled model evaluation ({date_str})",
        f"models: {tags}",
        "",
        "## Dataset",
        "",
        f"- human-labelled rows in scope: {coverage['labelled']}",
        f"- identical rows evaluated for every model: {coverage['evaluated']}",
        f"- missing scores: {missing}",
        f"- unknown clean_ids: {unknown}",
        f"- text sources: {sources}",
        "",
        "Only rows with a score for every model are evaluated. Macro F1 includes labels",
        "present in the human labels or model predictions.",
        "",
        "## Overall metrics",
        "",
        "| model | role | accuracy | macro F1 | mean confidence |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key in model_keys:
        metrics = comp[key]
        lines.append(
            f"| {key} | {MODEL_ROLES.get(key, '')} | {metrics['accuracy'] * 100:.1f}% "
            f"| {metrics['macro_f1']:.3f} | {metrics['mean_confidence']:.3f} |"
        )
    lines += [
        "",
        "## Per-class metrics",
        "",
        "| model | label | precision | recall | F1 | support |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key in model_keys:
        for label in LABEL_ORDER:
            metrics = comp[key]["per_label"][label]
            lines.append(
                f"| {key} | {label} | {metrics['precision']:.3f} | {metrics['recall']:.3f} "
                f"| {metrics['f1']:.3f} | {metrics['support']} |"
            )
    lines += ["", "## Confusion matrices (rows = human, cols = predicted)", ""]
    for key in model_keys:
        lines += [
            f"### {key}",
            "",
            "| human \\ predicted | " + " | ".join(LABEL_ORDER) + " |",
            "| --- | " + " | ".join("---" for _ in LABEL_ORDER) + " |",
        ]
        for actual in LABEL_ORDER:
            values = [str(comp[key]["confusion"][actual][predicted]) for predicted in LABEL_ORDER]
            lines.append(f"| {actual} | " + " | ".join(values) + " |")
        lines.append("")
    return "\n".join(lines)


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


def cmd_evaluate(args, conn):
    if args.sample is not None:
        print("error: --sample is only available for pairwise comparison", file=sys.stderr)
        return 2
    try:
        labels = load_human_labels(args.labels)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    model_keys = list(EVALUATION_MODELS)
    rows, coverage = fetch_labelled_scores(conn, labels, model_keys, ticker=args.ticker)
    if not rows:
        missing = ", ".join(f"{key}={coverage['missing'][key]}" for key in model_keys)
        print(
            "error: no human-labelled rows have scores for all three models; "
            f"run `python sentiment.py --all` (missing: {missing})",
            file=sys.stderr,
        )
        return 1
    comp = compute_evaluation(rows, model_keys)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_str = utcnow().date().isoformat()
    md_path = out_dir / f"model_evaluation_{date_str}.md"
    md_path.write_text(
        render_evaluation_markdown(comp, coverage, date_str, model_keys),
        encoding="utf-8",
    )
    if any(coverage["missing"].values()) or coverage["unknown_ids"]:
        print("warning: incomplete or unknown labels excluded; see report coverage", file=sys.stderr)
    if len(coverage["text_sources"]) > 1:
        print("warning: labelled evaluation spans multiple TEXT_SOURCE values", file=sys.stderr)
    for key in model_keys:
        metrics = comp[key]
        print(
            f"{model_tag(key)}: {metrics['n']} shared labelled rows, "
            f"accuracy {metrics['accuracy'] * 100:.1f}%, macro F1 {metrics['macro_f1']:.3f}"
        )
    print(f"report: {md_path}")
    return 0


def cmd_compare(args):
    primary = model_tag(PRIMARY)
    secondary = model_tag(SECONDARY)
    conn = db.get_conn(args.db)
    if args.labels is not None:
        try:
            return cmd_evaluate(args, conn)
        finally:
            conn.close()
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
        description="Part 5: pairwise disagreement or three-model human-labelled evaluation (read-only)",
    )
    parser.add_argument("--db", default=str(db.DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
    parser.add_argument("--sample", type=int, default=None,
                        help="pairwise comparison: deterministic seeded sample of N shared rows (default: all)")
    parser.add_argument("--labels", help="CSV with clean_id,label columns for three-model evaluation")
    parser.add_argument("--ticker", help="restrict to one ticker")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="report output dir (default: reports/)")
    parser.set_defaults(func=cmd_compare)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

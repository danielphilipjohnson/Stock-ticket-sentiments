#!/usr/bin/env python3
"""Part 3: Sentiment scoring (sentiment.py).

Scores every unscored clean_articles.text with a Hugging Face model running
locally on CPU and writes sentiment_scores (UNIQUE(clean_id, model), so
re-runs never double-score).

CLI: python sentiment.py [--db PATH] [--model cardiffnlp|finbert|distilbert]
                          [--ticker SLGL] [--limit n] [--all]
"""

import argparse
import os
import sys
from pathlib import Path

import db
from util import iso, utcnow

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / "data" / "hf"))

MODEL_CHOICES = {
    "cardiffnlp": (
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7",
    ),
    "finbert": (
        "ProsusAI/finbert",
        "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031",
    ),
    "distilbert": (
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "714eb0fa89d2f80546fda750413ed43d93601a13",
    ),
}
DEFAULT_MODEL = "cardiffnlp"
BATCH_SIZE = 16
CANONICAL_LABELS = ("negative", "neutral", "positive")
LABEL_ALIASES = {"neg": "negative", "pos": "positive", "neu": "neutral"}


def model_tag(model_key):
    """Row value for the model column: short name @ pinned revision."""
    _, revision = MODEL_CHOICES[model_key]
    return f"{model_key}@{revision[:7]}"


def canonical_label(raw_label, id2label=None):
    """Map a raw pipeline label to the canonical {negative, neutral, positive}.

    Recent cardiffnlp configs return words directly; older LABEL_0/1/2 labels
    are resolved through id2label, then by class count (3-class -> canonical
    order, 2-class sst-2 -> negative/positive, which has no neutral)."""
    label = str(raw_label).strip().lower()
    if id2label and label.startswith("label_"):
        try:
            index = int(label.split("_")[1])
        except ValueError:
            index = None
        if index is not None:
            mapped = id2label.get(index, id2label.get(str(index)))
            if mapped is not None:
                mapped_label = str(mapped).strip().lower()
                if not mapped_label.startswith("label_"):
                    label = mapped_label
            if label.startswith("label_") and 0 <= index < len(id2label):
                if len(id2label) == 3:
                    label = CANONICAL_LABELS[index]
                elif len(id2label) == 2:
                    label = ("negative", "positive")[index]
    label = LABEL_ALIASES.get(label, label)
    if label not in CANONICAL_LABELS:
        raise ValueError(f"cannot map model label {raw_label!r} to {CANONICAL_LABELS}")
    return label


def build_pipeline(model_key):
    from transformers import pipeline

    model_id, revision = MODEL_CHOICES[model_key]
    return pipeline("sentiment-analysis", model=model_id, revision=revision, truncation=True)


def select_unscored(conn, model, ticker=None, limit=None):
    sql = """SELECT c.id, c.ticker, c.published_at, c.text, c.text_source FROM clean_articles c
             WHERE NOT EXISTS (
                 SELECT 1 FROM sentiment_scores s
                 WHERE s.clean_id = c.id AND s.model = ?
             )"""
    params = [model]
    if ticker:
        sql += " AND c.ticker = ?"
        params.append(ticker.upper())
    sql += " ORDER BY c.published_at, c.id"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


def score_pending(conn, model_key, scorer=None, ticker=None, limit=None,
                  batch_size=BATCH_SIZE, now=None, progress=None):
    if model_key not in MODEL_CHOICES:
        raise ValueError(f"model must be one of {tuple(MODEL_CHOICES)}, got {model_key!r}")
    model = model_tag(model_key)
    rows = select_unscored(conn, model, ticker=ticker, limit=limit)
    if not rows:
        return {"model": model, "scored": 0, "labels": {}}
    if scorer is None:
        pipe = build_pipeline(model_key)
        id2label = getattr(getattr(pipe, "model", None), "config", None)
        id2label = getattr(id2label, "id2label", None)
        def scorer(texts):
            return pipe(texts, batch_size=batch_size, truncation=True)
    else:
        id2label = getattr(scorer, "id2label", None)
    scored_at = iso(now or utcnow())
    progress = progress or (lambda msg: None)
    labels = dict.fromkeys(CANONICAL_LABELS, 0)
    total = len(rows)
    for start in range(0, total, batch_size):
        batch = rows[start:start + batch_size]
        results = scorer([row["text"] for row in batch])
        for row, result in zip(batch, results):
            label = canonical_label(result["label"], id2label)
            confidence = float(result.get("score", result.get("confidence", 0.0)))
            conn.execute(
                """INSERT OR IGNORE INTO sentiment_scores
                   (clean_id, model, label, confidence, scored_at, text_source)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (row["id"], model, label, confidence, scored_at, row["text_source"]),
            )
            labels[label] += 1
        progress(f"[{model}] scored {min(start + batch_size, total)}/{total}")
    conn.commit()
    return {"model": model, "scored": total, "labels": labels}


def cmd_score(args):
    conn = db.get_conn(args.db)
    models = list(MODEL_CHOICES) if args.all else [args.model]
    for model_key in models:
        model = model_tag(model_key)
        sources = db.distinct_text_sources(conn, model=model)
        if len(sources) > 1:
            print(f"warning: scores for {model} span multiple TEXT_SOURCE values "
                  f"({', '.join(sources)}); comparisons may not be apples-to-apples")
        summary = score_pending(
            conn, model_key, ticker=args.ticker, limit=args.limit, progress=print,
        )
        print(f"{summary['model']}: scored {summary['scored']}")
        for label in CANONICAL_LABELS:
            print(f"  {label:<8} {summary['labels'].get(label, 0)}")
    conn.close()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="sentiment.py",
        description="Part 3: score clean_articles.text with a local HF sentiment model",
    )
    parser.add_argument("--db", default=str(db.DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=tuple(MODEL_CHOICES),
                        help="model key (default: cardiffnlp, the primary)")
    parser.add_argument("--ticker", help="only score this ticker")
    parser.add_argument("--limit", type=int, default=None, help="max rows to score this run")
    parser.add_argument("--all", action="store_true", help="score with every model in MODEL_CHOICES")
    parser.set_defaults(func=cmd_score)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

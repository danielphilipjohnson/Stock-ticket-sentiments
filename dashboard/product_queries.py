"""Read-only queries and presentation logic for the product dashboard."""

import compare_models
import report
import sentiment

PRIMARY_MODEL = "cardiffnlp"
DEFAULT_ALTERNATIVE_MODEL = "finbert"
AGGREGATE_LABEL_THRESHOLD = 0.25
LOW_CONFIDENCE_THRESHOLD = 0.60
EXPLAINER_DISCLAIMER = (
    "Comparison explanations describe prediction and label-space differences, not attention weights "
    "or causal feature attribution. Headline topics are rule-based context, not model features."
)
TOPIC_TERMS = {
    "Earnings": ("earnings", "quarterly results", "financial results", "guidance", "profit", "loss"),
    "FDA & regulatory": (
        "fda", "approval", "regulatory", "investigation", "nasdaq", "compliance", "subpoena", "probe",
    ),
    "Acquisitions": ("acquisition", "acquires", "acquire", "merger", "takeover", "stake"),
    "Analyst actions": ("upgrade", "downgrade", "price target", "analyst", "buy rating", "sell rating"),
    "Revenue growth": ("revenue growth", "revenue rose", "sales growth", "record revenue", "beats expectations"),
    "Debt & liquidity": ("debt", "liquidity", "cash flow", "credit facility", "loan", "leverage"),
    "Executive changes": (
        "ceo", "cfo", "chief executive", "chief financial", "resigns", "departure", "appoints",
    ),
    "Share dilution": ("dilution", "dilutive", "share offering", "equity offering", "stock offering", "new shares"),
    "Bankruptcy warnings": ("bankruptcy", "chapter 11", "going concern", "insolvency", "default"),
    "Contracts & partnerships": ("partnership", "contract", "awarded", "license", "ai infrastructure"),
}


def model_metadata(model_key):
    return {
        "key": model_key,
        "tag": sentiment.model_tag(model_key),
        "role": compare_models.MODEL_ROLES.get(model_key, ""),
        "has_neutral": model_key != "distilbert",
    }


def all_model_metadata():
    return [model_metadata(key) for key in compare_models.EVALUATION_MODELS]


def _news_row(row, model_keys):
    predictions = {}
    for index, key in enumerate(model_keys):
        label = row[f"model_{index}_label"]
        confidence = row[f"model_{index}_confidence"]
        predictions[key] = (
            {"label": label, "confidence": confidence}
            if label is not None else None
        )
    return {
        "clean_id": row["clean_id"],
        "ticker": row["ticker"],
        "headline": row["headline_clean"],
        "text_preview": row["text_preview"],
        "source": row["source"],
        "source_url": row["url_norm"],
        "published_at": row["published_at"],
        "text_source": row["text_source"],
        "predictions": predictions,
    }


def fetch_news(conn, ticker=None, limit=50, clean_id=None, model_keys=compare_models.EVALUATION_MODELS):
    model_keys = list(model_keys)
    prediction_columns = ",\n".join(
        f"MAX(CASE WHEN s.model = ? THEN s.label END) AS model_{index}_label,\n"
        f"MAX(CASE WHEN s.model = ? THEN s.confidence END) AS model_{index}_confidence"
        for index in range(len(model_keys))
    )
    params = [sentiment.model_tag(key) for key in model_keys for _ in range(2)]
    sql = f"""SELECT c.id AS clean_id, c.ticker, c.headline_clean,
                     substr(c.text, 1, 500) AS text_preview, c.source, c.url_norm,
                     c.published_at, c.text_source,
                     {prediction_columns}
              FROM clean_articles c
              LEFT JOIN sentiment_scores s ON s.clean_id = c.id
                AND s.text_source = c.text_source
              WHERE 1=1"""
    if ticker:
        sql += " AND c.ticker = ?"
        params.append(ticker.upper())
    if clean_id is not None:
        sql += " AND c.id = ?"
        params.append(clean_id)
    sql += " GROUP BY c.id ORDER BY c.published_at DESC, c.id DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [_news_row(dict(row), model_keys) for row in rows]


def overview(conn):
    tracked = conn.execute("SELECT COUNT(DISTINCT ticker) AS n FROM articles").fetchone()["n"]
    analysed = conn.execute("SELECT COUNT(*) AS n FROM clean_articles").fetchone()["n"]
    primary = conn.execute(
        """SELECT COUNT(*) AS n,
                  COALESCE(SUM(CASE WHEN s.label = 'positive' THEN 1 ELSE 0 END), 0) AS positive
           FROM sentiment_scores s JOIN clean_articles c ON c.id = s.clean_id
           WHERE s.model = ? AND s.text_source = c.text_source""",
        (sentiment.model_tag(PRIMARY_MODEL),),
    ).fetchone()
    model_tags = [sentiment.model_tag(key) for key in compare_models.EVALUATION_MODELS]
    placeholders = ",".join("?" for _ in model_tags)
    agreement = conn.execute(
        f"""SELECT COUNT(*) AS shared,
                   COALESCE(SUM(CASE WHEN label_count = 1 THEN 1 ELSE 0 END), 0) AS agreed
            FROM (
                SELECT c.id, COUNT(DISTINCT s.model) AS model_count,
                       COUNT(DISTINCT s.label) AS label_count
                FROM clean_articles c
                JOIN sentiment_scores s ON s.clean_id = c.id AND s.text_source = c.text_source
                WHERE s.model IN ({placeholders})
                GROUP BY c.id
                HAVING model_count = ?
            )""",
        [*model_tags, len(model_tags)],
    ).fetchone()
    return {
        "tracked_companies": tracked,
        "news_analysed": analysed,
        "scored_news": primary["n"],
        "positive_news_pct": primary["positive"] / primary["n"] * 100 if primary["n"] else 0.0,
        "shared_model_rows": agreement["shared"],
        "model_agreement_pct": agreement["agreed"] / agreement["shared"] * 100 if agreement["shared"] else 0.0,
    }


def aggregate_label(score):
    if score is None:
        return None
    if score >= AGGREGATE_LABEL_THRESHOLD:
        return "positive"
    if score <= -AGGREGATE_LABEL_THRESHOLD:
        return "negative"
    return "neutral"


def company_sentiment(conn, ticker, model_key=PRIMARY_MODEL):
    ticker = ticker.upper()
    rows = conn.execute(
        """SELECT s.clean_id, s.label, s.confidence, c.published_at, c.headline_clean
           FROM sentiment_scores s JOIN clean_articles c ON c.id = s.clean_id
           WHERE c.ticker = ? AND s.model = ? AND s.text_source = c.text_source
           ORDER BY c.published_at, c.id""",
        (ticker, sentiment.model_tag(model_key)),
    ).fetchall()
    total = len(rows)
    counts = dict.fromkeys(report.LABEL_ORDER, 0)
    days = {}
    confidence_total = 0.0
    score_total = 0.0
    for row in rows:
        counts[row["label"]] += 1
        confidence_total += row["confidence"]
        score = report.LABEL_SCORE[row["label"]]
        score_total += score
        if row["published_at"]:
            day = row["published_at"][:10]
            days.setdefault(day, []).append(score)
    score = score_total / total if total else None
    latest = None
    if rows:
        row = rows[-1]
        latest = {
            "clean_id": row["clean_id"],
            "label": row["label"],
            "confidence": row["confidence"],
            "published_at": row["published_at"],
            "headline": row["headline_clean"],
        }
    return {
        "ticker": ticker,
        "model": model_metadata(model_key),
        "total": total,
        "score": score,
        "label": aggregate_label(score),
        "mean_confidence": confidence_total / total if total else None,
        "distribution": {
            label: {
                "count": counts[label],
                "pct": counts[label] / total * 100 if total else 0.0,
            }
            for label in report.LABEL_ORDER
        },
        "trend": [
            {"date": day, "score": sum(values) / len(values), "headlines": len(values)}
            for day, values in sorted(days.items())
        ],
        "latest": latest,
        "method": (
            "Mean of positive=1, neutral=0, negative=-1. Aggregate labels use "
            f"thresholds of ±{AGGREGATE_LABEL_THRESHOLD}."
        ),
    }


def extract_topic_signals(text):
    folded = text.casefold()
    signals = []
    for topic, terms in TOPIC_TERMS.items():
        matched = [term for term in terms if term in folded]
        if matched:
            signals.append({"topic": topic, "matched_terms": matched})
    return signals


def build_explanation(item, alternative_key, human_label=None, primary_key=PRIMARY_MODEL):
    primary = item["predictions"].get(primary_key)
    alternative = item["predictions"].get(alternative_key)
    primary_meta = model_metadata(primary_key)
    alternative_meta = model_metadata(alternative_key)
    reasons = []
    confidence_gap = None
    if primary is None or alternative is None:
        reasons.append("Both models need a score for the same text source before their predictions can be compared.")
    else:
        primary_label = primary["label"]
        alternative_label = alternative["label"]
        if primary_label == alternative_label:
            reasons.append(f"Both models predict {primary_label}; there is no label disagreement.")
        else:
            reasons.append(
                f"{primary_key} predicts {primary_label}, while {alternative_key} predicts {alternative_label}."
            )
            if "neutral" in (primary_label, alternative_label):
                reasons.append("The key difference is whether the headline is treated as neutral or directional.")
            if {primary_label, alternative_label} == {"negative", "positive"}:
                reasons.append("The models disagree on the direction of the news, not only its intensity.")
            for key, other_label in (
                (primary_key, alternative_label),
                (alternative_key, primary_label),
            ):
                if other_label == "neutral" and not model_metadata(key)["has_neutral"]:
                    reasons.append(
                        f"{key} uses a binary label space and cannot emit neutral, "
                        "so it must choose positive or negative."
                    )
        confidence_gap = abs(primary["confidence"] - alternative["confidence"])
        if confidence_gap == 0:
            reasons.append("Both models report the same confidence.")
        else:
            more_confident = primary_key if primary["confidence"] > alternative["confidence"] else alternative_key
            reasons.append(f"{more_confident} is more confident by {confidence_gap * 100:.1f} percentage points.")
        if min(primary["confidence"], alternative["confidence"]) < LOW_CONFIDENCE_THRESHOLD:
            reasons.append("At least one prediction has confidence below 60%; treat it as lower-confidence.")
    human = None
    if human_label is not None:
        human = {"label": human_label}
        for key, prediction in ((primary_key, primary), (alternative_key, alternative)):
            if prediction is not None:
                human[f"{key}_correct"] = prediction["label"] == human_label
        if primary is not None and alternative is not None:
            reasons.append(f"The human label is {human_label}; correctness is shown separately from model agreement.")
    return {
        **item,
        "primary_model": primary_meta,
        "alternative_model": alternative_meta,
        "primary": primary,
        "alternative": alternative,
        "confidence_gap": confidence_gap,
        "reasons": reasons,
        "signals": extract_topic_signals(item["headline"]),
        "human": human,
        "disclaimer": EXPLAINER_DISCLAIMER,
    }

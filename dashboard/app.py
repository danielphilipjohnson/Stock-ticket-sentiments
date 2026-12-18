"""Gradio dashboard over data/sentiment.db (read-only). Run: python -m dashboard"""

import argparse
import sqlite3
from pathlib import Path

import db
from dashboard import queries

DEFAULT_PORT = 7860


def ro_conn(db_path):
    path = Path(db_path)
    uri = f"file:{path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def build_app(db_path, reports_dir):
    import gradio as gr
    import pandas as pd

    def table(rows):
        if rows:
            return pd.DataFrame(rows)
        return pd.DataFrame({"note": ["(no rows — adjust filters or press Refresh)"]})

    def with_conn(fn):
        def wrapper(*args):
            conn = ro_conn(db_path)
            try:
                return fn(conn, *args)
            finally:
                conn.close()
        return wrapper

    def ticker_choices():
        return with_conn(lambda c: queries.tickers(c))()

    def model_choices():
        return with_conn(lambda c: queries.models(c))() or ["cardiffnlp"]

    with gr.Blocks(title="Stock-ticket-sentiments dashboard") as demo:
        gr.Markdown("# Stock-ticket-sentiments dashboard (read-only)")
        ticker = gr.Dropdown(choices=ticker_choices(), label="Ticker", interactive=True)
        model = gr.Dropdown(choices=model_choices(), label="Model", interactive=True)
        refresh = gr.Button("Refresh")

        with gr.Tabs():
            with gr.Tab("Health"):
                health = gr.Dataframe(label="Scrape health per ticker")
            with gr.Tab("Raw articles"):
                status = gr.Dropdown(choices=[None, "pending", "success", "bad", "blocked"], label="Status")
                articles = gr.Dataframe(label="articles", interactive=True)
                with gr.Row():
                    article_id_box = gr.Number(label="Article ID", value=None, precision=0)
                    view_btn = gr.Button("View article")
                article_detail_md = gr.Markdown(
                    "_click a row (or enter an ID and press View article) to see the full article_")
            with gr.Tab("Rejected & blocked"):
                bad = gr.Dataframe(label="bad_content + blocked fetches")
            with gr.Tab("Fundamentals"):
                funds = gr.Dataframe(label="fundamentals")
            with gr.Tab("Clean articles"):
                clean_df = gr.Dataframe(label="clean_articles")
                runs = gr.Dataframe(label="clean_runs")
            with gr.Tab("Scores"):
                scores = gr.Dataframe(label="sentiment_scores (joined)")
                cov = gr.Dataframe(label="coverage per model")
            with gr.Tab("Distribution"):
                dist = gr.Dataframe(label="label breakdown (ticker x model)")
            with gr.Tab("Disagreements"):
                dis = gr.Dataframe(label="top disagreements")
            with gr.Tab("Checks"):
                checks = gr.Dataframe(label="correctness checks")
            with gr.Tab("Reports"):
                reports_md = gr.Markdown(label="reports/")
                reports_gallery = gr.Gallery(label="charts")

        def dist_rows(t, m):
            if not (t and m):
                return pd.DataFrame({"note": ["pick a ticker and model"]})
            bd = with_conn(queries.label_distribution)(t, m)
            rows = [{"label": k, "count": bd["counts"][k], "pct": round(bd["pct"][k], 1)}
                    for k in bd["counts"]]
            rows.append({"label": "mean_confidence", "count": round(bd["mean_confidence"], 3), "pct": ""})
            rows.append({"label": "total", "count": bd["total"], "pct": ""})
            return pd.DataFrame(rows)

        def refresh_all(t, m, st):
            return (
                table(with_conn(queries.scrape_health)()),
                table(with_conn(queries.list_articles)(t, st)),
                table(with_conn(queries.list_rejected)()),
                table(with_conn(queries.list_fundamentals)(t)),
                table(with_conn(queries.list_clean_articles)(t)),
                table(with_conn(queries.list_clean_runs)()),
                table(with_conn(queries.list_scores)(t, m)),
                table(with_conn(queries.coverage)()),
                dist_rows(t, m),
                table(with_conn(queries.disagreements)(t)),
                table(with_conn(queries.correctness_checks)()),
                reports_view(),
                reports_gallery_view(),
            )

        def show_article(a, b):
            df = a if isinstance(a, pd.DataFrame) else (b if isinstance(b, pd.DataFrame) else None)
            evt = b if df is a else a
            if df is None or getattr(evt, "index", None) is None:
                return "_click a row to see the full article_"
            row = evt.index[0]
            if row >= len(df):
                return "_row out of range_"
            detail = with_conn(queries.article_detail)(int(df.iloc[row, 0]))
            if detail is None:
                return "_article not found_"
            return format_article(detail)

        def pick_id(a, b):
            df = a if isinstance(a, pd.DataFrame) else (b if isinstance(b, pd.DataFrame) else None)
            evt = b if df is a else a
            if df is None or getattr(evt, "index", None) is None:
                return None
            return int(df.iloc[evt.index[0], 0])

        def show_by_id(article_id):
            if article_id is None:
                return "_enter an article ID_"
            detail = with_conn(queries.article_detail)(int(article_id))
            if detail is None:
                return "_article not found_"
            return format_article(detail)

        def format_article(detail):
            content = detail["content"] or f"_(no content fetched — status={detail['status']})_"
            return (
                f"### #{detail['id']} {detail['headline']}\n\n"
                f"- ticker: **{detail['ticker']}** · source: {detail['source'] or 'n/a'} · "
                f"status: **{detail['status']}** · attempts: {detail['attempts']}\n"
                f"- published: {detail['published_date']} {detail['published_time'] or ''} · "
                f"discovered: {detail['discovered_at']}\n"
                f"- url: {detail['url']}\n"
                + (f"- last error: `{detail['last_error']}`\n" if detail["last_error"] else "")
                + f"\n**content ({detail['content_chars']} chars):**\n\n{content}"
            )

        outputs = [health, articles, bad, funds, clean_df, runs, scores, cov,
                   dist, dis, checks, reports_md, reports_gallery]

        def reports_view():
            files = queries.list_reports(reports_dir)
            if not files:
                return "_no reports yet — run the pipeline first_"
            return "\n".join(f"- `{f['name']}`" for f in files)

        def reports_gallery_view():
            return [(f["path"], f["name"]) for f in queries.list_reports(reports_dir)
                    if f["name"].lower().endswith((".png", ".jpg", ".jpeg"))]

        refresh.click(refresh_all, inputs=[ticker, model, status], outputs=outputs)
        demo.load(refresh_all, inputs=[ticker, model, status], outputs=outputs)
        articles.select(pick_id, inputs=[articles], outputs=article_id_box)
        articles.select(show_article, inputs=[articles], outputs=article_detail_md)
        view_btn.click(show_by_id, inputs=[article_id_box], outputs=article_detail_md)
    return demo


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dashboard",
                                     description="Read-only Gradio dashboard over the sentiment DB")
    parser.add_argument("--db", default=str(db.DB_PATH), help="SQLite DB path (default: data/sentiment.db)")
    parser.add_argument("--reports", default=str(Path(db.DB_PATH).parent.parent / "reports"),
                        help="reports dir (default: reports/)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    demo = build_app(args.db, args.reports)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, show_error=True)


if __name__ == "__main__":
    main()

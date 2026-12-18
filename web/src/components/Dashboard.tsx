"use client";

import { useEffect, useState } from "react";
import {
  errorMessage,
  getCompanies,
  getCompanySentiment,
  getEvaluation,
  getExplanation,
  getNews,
  getOverview,
} from "@/lib/api";
import { formatPercent, formatRatio, formatScore, modelName } from "@/lib/format";
import type {
  Company,
  CompanySentiment,
  EvaluationResponse,
  Explanation,
  NewsItem,
  Overview,
} from "@/lib/types";
import { EvaluationPanel } from "./EvaluationPanel";
import { ExplanationPanel } from "./ExplanationPanel";
import { NewsList } from "./NewsList";
import { SentimentBadge } from "./SentimentBadge";
import { TrendChart } from "./TrendChart";

const PRIMARY_KEY = "cardiffnlp";
const ALTERNATIVES = ["finbert", "distilbert"];
const LABELS = ["negative", "neutral", "positive"] as const;

export function Dashboard() {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [companies, setCompanies] = useState<Company[]>([]);
  const [ticker, setTicker] = useState("");
  const [alternative, setAlternative] = useState("finbert");
  const [sentiment, setSentiment] = useState<CompanySentiment | null>(null);
  const [news, setNews] = useState<NewsItem[]>([]);
  const [evaluation, setEvaluation] = useState<EvaluationResponse | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [initialLoading, setInitialLoading] = useState(true);
  const [companyLoading, setCompanyLoading] = useState(false);
  const [explanationLoading, setExplanationLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let cancelled = false;
    async function loadInitial() {
      setInitialLoading(true);
      try {
        const [overviewData, companyData] = await Promise.all([getOverview(), getCompanies()]);
        if (cancelled) {
          return;
        }
        setOverview(overviewData);
        setCompanies(companyData.companies);
        setTicker((current) => current || companyData.companies[0]?.ticker || "");
        setError(null);
      } catch (cause) {
        if (!cancelled) {
          setError(errorMessage(cause));
        }
      } finally {
        if (!cancelled) {
          setInitialLoading(false);
        }
      }
    }
    void loadInitial();
    return () => {
      cancelled = true;
    };
  }, [refreshKey]);

  useEffect(() => {
    let cancelled = false;
    if (!ticker) {
      setSentiment(null);
      setNews([]);
      setEvaluation(null);
      setCompanyLoading(false);
      return;
    }
    async function loadCompany() {
      setCompanyLoading(true);
      setExplanation(null);
      try {
        const [sentimentData, newsData, evaluationData] = await Promise.all([
          getCompanySentiment(ticker),
          getNews(ticker, alternative),
          getEvaluation(ticker),
        ]);
        if (cancelled) {
          return;
        }
        setSentiment(sentimentData);
        setNews(newsData.items);
        setEvaluation(evaluationData);
        setSelectedId((current) => (
          newsData.items.some((item) => item.clean_id === current)
            ? current
            : newsData.items[0]?.clean_id ?? null
        ));
        setError(null);
      } catch (cause) {
        if (!cancelled) {
          setError(errorMessage(cause));
        }
      } finally {
        if (!cancelled) {
          setCompanyLoading(false);
        }
      }
    }
    void loadCompany();
    return () => {
      cancelled = true;
    };
  }, [ticker, alternative, refreshKey]);

  useEffect(() => {
    let cancelled = false;
    const cleanId = selectedId;
    if (cleanId === null) {
      setExplanation(null);
      setExplanationLoading(false);
      return;
    }
    async function loadExplanation(cleanId: number) {
      setExplanationLoading(true);
      try {
        const data = await getExplanation(cleanId, alternative);
        if (!cancelled) {
          setExplanation(data);
          setError(null);
        }
      } catch (cause) {
        if (!cancelled) {
          setError(errorMessage(cause));
        }
      } finally {
        if (!cancelled) {
          setExplanationLoading(false);
        }
      }
    }
    void loadExplanation(cleanId);
    return () => {
      cancelled = true;
    };
  }, [selectedId, alternative]);

  const cards = [
    {
      label: "Tracked companies",
      value: overview?.tracked_companies.toString() ?? "—",
      note: "Distinct tickers in raw articles",
    },
    {
      label: "News analysed",
      value: overview?.news_analysed.toLocaleString() ?? "—",
      note: `${overview?.scored_news.toLocaleString() ?? "—"} with primary-model scores`,
    },
    {
      label: "Positive news",
      value: formatPercent(overview?.positive_news_pct),
      note: "Primary-model positive share",
      positive: true,
    },
    {
      label: "Model agreement",
      value: formatPercent(overview?.model_agreement_pct),
      note: `${overview?.shared_model_rows.toLocaleString() ?? "—"} complete three-model rows`,
    },
  ];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Stock ticket sentiments</p>
          <h1>Market Intelligence</h1>
          <p className="subtitle">Financial sentiment with visible model comparisons and evaluation evidence.</p>
        </div>
        <div className="data-status"><span /> Read-only pipeline data</div>
      </header>
      <main>
        <section className="controls" aria-label="Dashboard controls">
          <label>
            Company
            <select
              value={ticker}
              onChange={(event) => {
                setTicker(event.target.value);
                setSelectedId(null);
              }}
              disabled={initialLoading || companies.length === 0}
            >
              {companies.length === 0 && <option value="">No companies available</option>}
              {companies.map((company) => (
                <option value={company.ticker} key={company.ticker}>{company.ticker}</option>
              ))}
            </select>
          </label>
          <label>
            Alternative model
            <select value={alternative} onChange={(event) => setAlternative(event.target.value)}>
              {ALTERNATIVES.map((key) => <option value={key} key={key}>{modelName(key)}</option>)}
            </select>
          </label>
          <div className="label-status">
            {overview?.evaluation_configured
              ? `${overview.labelled_news} human labels configured`
              : "No human labels configured"}
          </div>
          <button
            type="button"
            className="refresh-button"
            onClick={() => setRefreshKey((value) => value + 1)}
            disabled={initialLoading || companyLoading}
          >
            {companyLoading ? "Updating…" : "Refresh data"}
          </button>
        </section>
        {error && (
          <div className="error-banner" role="alert">
            <div>
              <strong>Dashboard data could not be loaded.</strong>
              <span>{error}. Check that the loopback Python API is running.</span>
            </div>
            <button type="button" onClick={() => setRefreshKey((value) => value + 1)}>Retry</button>
          </div>
        )}
        <section className="overview-grid" aria-label="Portfolio overview">
          {cards.map((card) => (
            <article className="metric-card" key={card.label}>
              <span>{card.label}</span>
              <strong className={card.positive ? "positive-text" : ""}>{card.value}</strong>
              <small>{card.note}</small>
            </article>
          ))}
        </section>
        <div className="product-grid">
          <section className="panel company-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">Company intelligence</span>
                <h2>{ticker || "Company sentiment"}</h2>
              </div>
              <SentimentBadge label={sentiment?.label ?? null} />
            </div>
            <div className="score-block">
              <span>Sentiment score</span>
              <strong>{formatScore(sentiment?.score)}</strong>
              <small>Mean confidence: {formatRatio(sentiment?.mean_confidence)}</small>
            </div>
            {companyLoading && !sentiment ? (
              <div className="empty-state">Loading company sentiment…</div>
            ) : (
              <TrendChart trend={sentiment?.trend ?? []} />
            )}
            <div className="distribution-row">
              {LABELS.map((label) => (
                <div key={label}>
                  <SentimentBadge label={label} />
                  <span>{sentiment?.distribution[label].count ?? 0} headlines</span>
                  <small>{formatPercent(sentiment?.distribution[label].pct)}</small>
                </div>
              ))}
            </div>
            <p className="method-note">{sentiment?.method ?? "Run the pipeline to populate sentiment scores."}</p>
          </section>
          <section className="panel news-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">Primary vs {modelName(alternative)}</span>
                <h2>Latest news</h2>
              </div>
              <span className="panel-count">{news.length} items</span>
            </div>
            <NewsList
              items={news}
              primaryKey={PRIMARY_KEY}
              alternativeKey={alternative}
              selectedId={selectedId}
              onSelect={setSelectedId}
            />
          </section>
        </div>
        <section className="panel explanation-panel">
          <div className="section-heading">
            <div>
              <span className="eyebrow">Evidence, not black-box attribution</span>
              <h2>Model explainability</h2>
            </div>
          </div>
          <ExplanationPanel explanation={explanation} loading={explanationLoading} />
        </section>
        <section className="panel evaluation-panel">
          <div className="section-heading">
            <div>
              <span className="eyebrow">Macro F1 first · {ticker || "all companies"}</span>
              <h2>Human-labelled evaluation performance</h2>
            </div>
          </div>
          <EvaluationPanel evaluation={evaluation} loading={companyLoading} />
        </section>
      </main>
      <footer>
        Analytical estimates only, not investment advice. Model comparisons do not establish causal feature attribution.
      </footer>
    </div>
  );
}

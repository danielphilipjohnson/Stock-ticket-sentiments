export type SentimentLabel = "negative" | "neutral" | "positive";

export interface ModelMeta {
  key: string;
  tag: string;
  role: string;
  has_neutral: boolean;
}

export interface Prediction {
  label: SentimentLabel;
  confidence: number;
}

export interface Overview {
  tracked_companies: number;
  news_analysed: number;
  scored_news: number;
  positive_news_pct: number;
  shared_model_rows: number;
  model_agreement_pct: number;
  evaluation_configured: boolean;
  labelled_news: number;
}

export interface Company {
  ticker: string;
}

export interface TrendPoint {
  date: string;
  score: number;
  headlines: number;
}

export interface LatestPrediction {
  clean_id: number;
  label: SentimentLabel;
  confidence: number;
  published_at: string | null;
  headline: string;
}

export interface CompanySentiment {
  ticker: string;
  model: ModelMeta;
  total: number;
  score: number | null;
  label: SentimentLabel | null;
  mean_confidence: number | null;
  distribution: Record<SentimentLabel, { count: number; pct: number }>;
  trend: TrendPoint[];
  latest: LatestPrediction | null;
  method: string;
}

export interface NewsItem {
  clean_id: number;
  ticker: string;
  headline: string;
  text_preview: string;
  source: string | null;
  source_url: string;
  published_at: string | null;
  text_source: string;
  predictions: Record<string, Prediction | null>;
  human_label?: SentimentLabel | null;
}

export interface NewsResponse {
  ticker: string | null;
  primary_model: ModelMeta;
  alternative_model: ModelMeta;
  items: NewsItem[];
}

export interface TopicSignal {
  topic: string;
  matched_terms: string[];
}

export interface HumanComparison {
  label: SentimentLabel;
  cardiffnlp_correct?: boolean;
  finbert_correct?: boolean;
  distilbert_correct?: boolean;
}

export interface Explanation extends NewsItem {
  primary_model: ModelMeta;
  alternative_model: ModelMeta;
  primary: Prediction | null;
  alternative: Prediction | null;
  confidence_gap: number | null;
  reasons: string[];
  signals: TopicSignal[];
  human: HumanComparison | null;
  disclaimer: string;
}

export interface ClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface EvaluationMetrics {
  n: number;
  accuracy: number;
  macro_f1: number;
  mean_confidence: number;
  per_label: Record<SentimentLabel, ClassMetrics>;
  confusion: Record<SentimentLabel, Record<SentimentLabel, number>>;
}

export interface EvaluationCoverage {
  labelled: number;
  evaluated: number;
  unknown_ids: number[];
  missing: Record<string, number>;
  text_sources: string[];
}

export interface EvaluationResponse {
  configured: boolean;
  ticker: string | null;
  models: ModelMeta[];
  label_order: SentimentLabel[];
  coverage: EvaluationCoverage | null;
  metrics: Record<string, EvaluationMetrics>;
}

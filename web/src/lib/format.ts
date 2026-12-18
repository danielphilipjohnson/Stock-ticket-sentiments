import type { SentimentLabel, TrendPoint } from "./types";

export const MODEL_NAMES: Record<string, string> = {
  cardiffnlp: "CardiffNLP",
  finbert: "FinBERT",
  distilbert: "DistilBERT",
};

export function modelName(key: string): string {
  return MODEL_NAMES[key] ?? key;
}

export function formatRatio(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(digits)}%`;
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "—" : `${value.toFixed(digits)}%`;
}

export function formatScore(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return "—";
  }
  return value > 0 ? `+${value.toFixed(2)}` : value.toFixed(2);
}

export function formatDate(value: string | null): string {
  if (!value) {
    return "Unknown date";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return `${new Intl.DateTimeFormat("en-GB", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "UTC",
  }).format(date)} UTC`;
}

export function formatShortDate(value: string): string {
  const date = new Date(`${value.slice(0, 10)}T00:00:00Z`);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return new Intl.DateTimeFormat("en-GB", {
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  }).format(date);
}

export function labelText(label: SentimentLabel | null): string {
  if (!label) {
    return "Unscored";
  }
  return label.charAt(0).toUpperCase() + label.slice(1);
}

export interface ChartPoint {
  x: number;
  y: number;
  date: string;
  score: number;
}

export function buildTrendPath(
  trend: TrendPoint[],
  width = 640,
  height = 240,
  padding = 28,
): { points: ChartPoint[]; path: string; zeroY: number } {
  const points = trend.map((point, index) => {
    const x = trend.length === 1
      ? width / 2
      : padding + index * (width - 2 * padding) / (trend.length - 1);
    const clamped = Math.max(-1, Math.min(1, point.score));
    const y = padding + (1 - (clamped + 1) / 2) * (height - 2 * padding);
    return { x, y, date: point.date, score: point.score };
  });
  const path = points.map((point, index) => (
    `${index === 0 ? "M" : "L"} ${point.x.toFixed(2)} ${point.y.toFixed(2)}`
  )).join(" ");
  const zeroY = padding + (height - 2 * padding) / 2;
  return { points, path, zeroY };
}

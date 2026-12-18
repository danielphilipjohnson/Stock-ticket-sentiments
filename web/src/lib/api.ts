import type {
  Company,
  CompanySentiment,
  EvaluationResponse,
  Explanation,
  NewsResponse,
  Overview,
} from "./types";

const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

export async function apiFetch<T>(path: string): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    headers: { Accept: "application/json" },
    cache: "no-store",
  });
  if (!response.ok) {
    let message = `API request failed with status ${response.status}`;
    try {
      const body = await response.json() as { detail?: unknown };
      if (typeof body.detail === "string") {
        message = body.detail;
      } else if (body.detail !== undefined) {
        message = JSON.stringify(body.detail);
      }
    } catch {
      throw new Error(message);
    }
    throw new Error(message);
  }
  return await response.json() as T;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected error occurred";
}

export function getOverview(): Promise<Overview> {
  return apiFetch<Overview>("/api/overview");
}

export function getCompanies(): Promise<{ companies: Company[] }> {
  return apiFetch<{ companies: Company[] }>("/api/companies");
}

export function getCompanySentiment(ticker: string): Promise<CompanySentiment> {
  return apiFetch<CompanySentiment>(`/api/companies/${encodeURIComponent(ticker)}/sentiment`);
}

export function getNews(ticker: string, alternative: string): Promise<NewsResponse> {
  const query = new URLSearchParams({ ticker, alternative, limit: "50" });
  return apiFetch<NewsResponse>(`/api/news?${query.toString()}`);
}

export function getExplanation(cleanId: number, alternative: string): Promise<Explanation> {
  const query = new URLSearchParams({ alternative });
  return apiFetch<Explanation>(`/api/news/${cleanId}/explanation?${query.toString()}`);
}

export function getEvaluation(ticker?: string): Promise<EvaluationResponse> {
  const query = ticker ? `?${new URLSearchParams({ ticker }).toString()}` : "";
  return apiFetch<EvaluationResponse>(`/api/evaluation${query}`);
}

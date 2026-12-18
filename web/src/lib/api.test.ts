import { afterEach, describe, expect, it, vi } from "vitest";
import { apiFetch, getNews } from "./api";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("API client", () => {
  it("requests loopback JSON without caching", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("{\"status\":\"ok\"}", {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }));
    vi.stubGlobal("fetch", fetchMock);
    await expect(apiFetch<{ status: string }>("/api/health")).resolves.toEqual({ status: "ok" });
    expect(fetchMock).toHaveBeenCalledWith("http://127.0.0.1:8000/api/health", {
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
  });

  it("surfaces API error details", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{\"detail\":\"database unavailable\"}", {
      status: 503,
      headers: { "Content-Type": "application/json" },
    })));
    await expect(apiFetch("/api/overview")).rejects.toThrow("database unavailable");
  });

  it("encodes news query parameters", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("{\"items\":[]}", {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }));
    vi.stubGlobal("fetch", fetchMock);
    await getNews("A&B", "finbert");
    const url = fetchMock.mock.calls[0][0] as string;
    expect(url).toContain("ticker=A%26B");
    expect(url).toContain("alternative=finbert");
    expect(url).toContain("limit=50");
  });
});

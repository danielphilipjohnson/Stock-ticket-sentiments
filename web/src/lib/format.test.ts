import { describe, expect, it } from "vitest";
import {
  buildTrendPath,
  formatDate,
  formatPercent,
  formatRatio,
  formatScore,
  labelText,
  modelName,
} from "./format";

describe("format helpers", () => {
  it("formats ratios, percentages, scores, and missing values", () => {
    expect(formatRatio(0.856)).toBe("85.6%");
    expect(formatRatio(null)).toBe("—");
    expect(formatPercent(25)).toBe("25.0%");
    expect(formatScore(1 / 3)).toBe("+0.33");
    expect(formatScore(-0.5)).toBe("-0.50");
    expect(formatScore(0)).toBe("0.00");
    expect(formatScore(undefined)).toBe("—");
  });

  it("uses readable model and sentiment labels", () => {
    expect(modelName("finbert")).toBe("FinBERT");
    expect(modelName("another-model")).toBe("another-model");
    expect(labelText("positive")).toBe("Positive");
    expect(labelText(null)).toBe("Unscored");
  });

  it("handles missing and invalid dates", () => {
    expect(formatDate(null)).toBe("Unknown date");
    expect(formatDate("not-a-date")).toBe("not-a-date");
    expect(formatDate("2026-12-01T12:00:00+00:00")).toContain("UTC");
  });
});

describe("buildTrendPath", () => {
  it("maps the fixed negative-one to positive-one domain", () => {
    const result = buildTrendPath([
      { date: "2026-12-01", score: -1, headlines: 1 },
      { date: "2026-12-02", score: 1, headlines: 1 },
    ]);
    expect(result.points[0]).toMatchObject({ x: 28, y: 212 });
    expect(result.points[1]).toMatchObject({ x: 612, y: 28 });
    expect(result.zeroY).toBe(120);
    expect(result.path).toBe("M 28.00 212.00 L 612.00 28.00");
  });

  it("centers a single observation and clamps extreme scores", () => {
    const single = buildTrendPath([{ date: "2026-12-01", score: 0, headlines: 1 }]);
    expect(single.points[0]).toMatchObject({ x: 320, y: 120 });
    expect(single.path).toBe("M 320.00 120.00");
    const clamped = buildTrendPath([
      { date: "2026-12-01", score: -4, headlines: 1 },
      { date: "2026-12-02", score: 4, headlines: 1 },
    ]);
    expect(clamped.points[0].y).toBe(212);
    expect(clamped.points[1].y).toBe(28);
  });
});

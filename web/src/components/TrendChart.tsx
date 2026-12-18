import { buildTrendPath, formatScore, formatShortDate } from "@/lib/format";
import type { TrendPoint } from "@/lib/types";

export function TrendChart({ trend }: { trend: TrendPoint[] }) {
  if (trend.length === 0) {
    return <div className="empty-state">No dated sentiment observations for this company.</div>;
  }
  const width = 640;
  const height = 240;
  const padding = 28;
  const { points, path, zeroY } = buildTrendPath(trend, width, height, padding);
  const first = trend[0];
  const last = trend[trend.length - 1];
  return (
    <svg
      className="trend-chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-labelledby="sentiment-trend-title"
    >
      <title id="sentiment-trend-title">Daily mean sentiment from negative one to positive one</title>
      {[1, 0, -1].map((value) => {
        const y = value === 0 ? zeroY : value === 1 ? padding : height - padding;
        return (
          <g key={value}>
            <line className="chart-grid" x1={padding} x2={width - padding} y1={y} y2={y} />
            <text className="chart-axis-label" x={4} y={y + 4}>{value}</text>
          </g>
        );
      })}
      <path className="chart-line" d={path} />
      {points.map((point) => (
        <circle className="chart-point" key={`${point.date}-${point.x}`} cx={point.x} cy={point.y} r={5}>
          <title>{`${point.date}: ${formatScore(point.score)}`}</title>
        </circle>
      ))}
      <text className="chart-date" x={padding} y={height - 5}>{formatShortDate(first.date)}</text>
      {trend.length > 1 && (
        <text className="chart-date chart-date-end" x={width - padding} y={height - 5}>
          {formatShortDate(last.date)}
        </text>
      )}
    </svg>
  );
}

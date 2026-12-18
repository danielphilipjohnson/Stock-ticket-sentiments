import { formatDate, formatRatio, modelName } from "@/lib/format";
import type { NewsItem } from "@/lib/types";
import { SentimentBadge } from "./SentimentBadge";

interface NewsListProps {
  items: NewsItem[];
  primaryKey: string;
  alternativeKey: string;
  selectedId: number | null;
  onSelect: (cleanId: number) => void;
}

export function NewsList({ items, primaryKey, alternativeKey, selectedId, onSelect }: NewsListProps) {
  if (items.length === 0) {
    return <div className="empty-state">No cleaned news is available for this selection.</div>;
  }
  return (
    <ul className="news-list">
      {items.map((item) => {
        const primary = item.predictions[primaryKey] ?? null;
        const alternative = item.predictions[alternativeKey] ?? null;
        return (
          <li key={item.clean_id}>
            <button
              type="button"
              className={`news-item${selectedId === item.clean_id ? " news-item-selected" : ""}`}
              onClick={() => onSelect(item.clean_id)}
              aria-pressed={selectedId === item.clean_id}
            >
              <span className="news-ticker">{item.ticker}</span>
              <strong className="news-headline">{item.headline}</strong>
              <span className="news-predictions">
                <span>
                  {modelName(primaryKey)}
                  <SentimentBadge label={primary?.label ?? null} />
                  <small>{formatRatio(primary?.confidence)}</small>
                </span>
                <span>
                  {modelName(alternativeKey)}
                  <SentimentBadge label={alternative?.label ?? null} />
                  <small>{formatRatio(alternative?.confidence)}</small>
                </span>
              </span>
              <span className="news-meta">
                {item.source ?? "Unknown source"} · {formatDate(item.published_at)}
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

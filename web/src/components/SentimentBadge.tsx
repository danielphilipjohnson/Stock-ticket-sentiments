import { labelText } from "@/lib/format";
import type { SentimentLabel } from "@/lib/types";

export function SentimentBadge({ label }: { label: SentimentLabel | null }) {
  return (
    <span className={`sentiment-badge sentiment-${label ?? "unscored"}`}>
      {labelText(label)}
    </span>
  );
}

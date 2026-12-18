import { formatDate, formatRatio, modelName } from "@/lib/format";
import type { Explanation, HumanComparison } from "@/lib/types";
import { ConfidenceBar } from "./ConfidenceBar";
import { SentimentBadge } from "./SentimentBadge";

function correctness(human: HumanComparison, modelKey: string): boolean | undefined {
  if (modelKey === "cardiffnlp") {
    return human.cardiffnlp_correct;
  }
  if (modelKey === "finbert") {
    return human.finbert_correct;
  }
  if (modelKey === "distilbert") {
    return human.distilbert_correct;
  }
  return undefined;
}

function CorrectnessValue({ value }: { value: boolean | undefined }) {
  if (value === undefined) {
    return <span className="muted">Not scored</span>;
  }
  return <strong className={value ? "correct" : "incorrect"}>{value ? "Correct" : "Incorrect"}</strong>;
}

export function ExplanationPanel({ explanation, loading }: {
  explanation: Explanation | null;
  loading: boolean;
}) {
  if (loading) {
    return <div className="empty-state" aria-live="polite">Loading prediction comparison…</div>;
  }
  if (!explanation) {
    return <div className="empty-state">Select a headline to compare model predictions and review the evidence.</div>;
  }
  const human = explanation.human;
  return (
    <div className="explanation-content">
      <div className="section-heading">
        <div>
          <span className="eyebrow">{explanation.ticker} · prediction explanation</span>
          <h3>{explanation.headline}</h3>
        </div>
        {human && <SentimentBadge label={human.label} />}
      </div>
      <p className="news-meta">
        {explanation.source ?? "Unknown source"} · {formatDate(explanation.published_at)} · {explanation.text_source}
      </p>
      <a className="source-link" href={explanation.source_url} target="_blank" rel="noreferrer">
        Open original source
      </a>
      <p className="text-preview">{explanation.text_preview}</p>
      <div className="confidence-grid">
        <ConfidenceBar model={explanation.primary_model} prediction={explanation.primary} variant="primary" />
        <ConfidenceBar model={explanation.alternative_model} prediction={explanation.alternative} variant="alternative" />
      </div>
      <div className="confidence-gap">
        Confidence gap: <strong>{formatRatio(explanation.confidence_gap)} percentage points</strong>
      </div>
      <div className="explanation-section">
        <h4>Why the outputs differ</h4>
        <ul className="reason-list">
          {explanation.reasons.map((reason) => <li key={reason}>{reason}</li>)}
        </ul>
      </div>
      {human && (
        <div className="explanation-section">
          <h4>Against the human label</h4>
          <div className="human-grid">
            <div>
              <span>Human label</span>
              <SentimentBadge label={human.label} />
            </div>
            <div>
              <span>{modelName(explanation.primary_model.key)}</span>
              <CorrectnessValue value={correctness(human, explanation.primary_model.key)} />
            </div>
            <div>
              <span>{modelName(explanation.alternative_model.key)}</span>
              <CorrectnessValue value={correctness(human, explanation.alternative_model.key)} />
            </div>
          </div>
        </div>
      )}
      <div className="explanation-section">
        <h4>Headline context</h4>
        {explanation.signals.length > 0 ? (
          <div className="signal-list">
            {explanation.signals.map((signal) => (
              <div className="signal" key={signal.topic}>
                <strong>{signal.topic}</strong>
                <span>Matched: {signal.matched_terms.join(", ")}</span>
              </div>
            ))}
          </div>
        ) : (
          <p className="muted">No predefined headline topics matched.</p>
        )}
      </div>
      <p className="disclaimer"><strong>Interpretation limit:</strong> {explanation.disclaimer}</p>
    </div>
  );
}

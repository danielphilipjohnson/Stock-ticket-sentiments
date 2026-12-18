import { formatRatio, modelName } from "@/lib/format";
import type { ModelMeta, Prediction } from "@/lib/types";
import { SentimentBadge } from "./SentimentBadge";

interface ConfidenceBarProps {
  model: ModelMeta;
  prediction: Prediction | null;
  variant: "primary" | "alternative";
}

export function ConfidenceBar({ model, prediction, variant }: ConfidenceBarProps) {
  const confidence = prediction?.confidence ?? 0;
  return (
    <div className={`confidence-card confidence-${variant}`}>
      <div className="confidence-heading">
        <div>
          <strong>{modelName(model.key)}</strong>
          <span>{model.role}</span>
        </div>
        <SentimentBadge label={prediction?.label ?? null} />
      </div>
      {prediction ? (
        <>
          <div className="confidence-number">{formatRatio(prediction.confidence)}</div>
          <div
            className="confidence-track"
            role="progressbar"
            aria-label={`${modelName(model.key)} confidence`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(confidence * 100)}
          >
            <span style={{ width: `${Math.max(0, Math.min(100, confidence * 100))}%` }} />
          </div>
          <code>{model.tag}</code>
        </>
      ) : (
        <p className="muted">No score for the same text source.</p>
      )}
    </div>
  );
}

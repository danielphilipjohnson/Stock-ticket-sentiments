import { useState } from "react";
import { formatRatio, modelName } from "@/lib/format";
import type { EvaluationResponse } from "@/lib/types";

export function EvaluationPanel({ evaluation, loading }: {
  evaluation: EvaluationResponse | null;
  loading: boolean;
}) {
  const [selected, setSelected] = useState("");
  if (loading && !evaluation) {
    return <div className="empty-state">Loading human-labelled evaluation…</div>;
  }
  if (!evaluation) {
    return <div className="empty-state">Evaluation data is unavailable.</div>;
  }
  if (!evaluation.configured) {
    return (
      <div className="empty-state evaluation-empty">
        <strong>No human-labelled dataset is configured.</strong>
        <p>Start the API with a labelled CSV to compare accuracy and macro F1 on identical rows.</p>
        <code>python -m dashboard.api --labels my_labels.csv</code>
      </div>
    );
  }
  const coverage = evaluation.coverage;
  const modelKeys = Object.keys(evaluation.metrics);
  const selectedModel = selected && evaluation.metrics[selected] ? selected : modelKeys[0];
  const selectedMetrics = selectedModel ? evaluation.metrics[selectedModel] : undefined;
  if (!coverage || coverage.evaluated === 0 || !selectedMetrics) {
    return <div className="empty-state">No labelled rows have complete scores for all three models.</div>;
  }
  const hasMissing = Object.values(coverage.missing).some((value) => value > 0);
  return (
    <div className="evaluation-content">
      <div className="evaluation-coverage">
        <span><strong>{coverage.evaluated}</strong> identical labelled rows</span>
        <span>{coverage.labelled} labelled rows in scope</span>
        <span>Text: {coverage.text_sources.join(", ") || "none"}</span>
      </div>
      {(hasMissing || coverage.unknown_ids.length > 0) && (
        <p className="warning-note">
          Incomplete rows are excluded. Missing scores: {JSON.stringify(coverage.missing)}.
          Unknown IDs: {coverage.unknown_ids.join(", ") || "none"}.
        </p>
      )}
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Accuracy</th>
              <th>Macro F1</th>
              <th>Mean confidence</th>
              <th>Rows</th>
            </tr>
          </thead>
          <tbody>
            {evaluation.models.map((model) => {
              const metrics = evaluation.metrics[model.key];
              return (
                <tr key={model.key}>
                  <th scope="row">
                    {modelName(model.key)}
                    <span className="table-subtitle">{model.role}</span>
                  </th>
                  <td>{formatRatio(metrics.accuracy)}</td>
                  <td className="macro-cell">{metrics.macro_f1.toFixed(3)}</td>
                  <td>{formatRatio(metrics.mean_confidence)}</td>
                  <td>{metrics.n}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <details className="per-class-details">
        <summary>Per-class precision, recall, F1, and support</summary>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Class</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>Support</th>
              </tr>
            </thead>
            <tbody>
              {evaluation.models.flatMap((model) => {
                const metrics = evaluation.metrics[model.key];
                return evaluation.label_order.map((label) => {
                  const classMetrics = metrics.per_label[label];
                  return (
                    <tr key={`${model.key}-${label}`}>
                      <th scope="row">{modelName(model.key)}</th>
                      <td>{label}</td>
                      <td>{classMetrics.precision.toFixed(3)}</td>
                      <td>{classMetrics.recall.toFixed(3)}</td>
                      <td>{classMetrics.f1.toFixed(3)}</td>
                      <td>{classMetrics.support}</td>
                    </tr>
                  );
                });
              })}
            </tbody>
          </table>
        </div>
      </details>
      <div className="confusion-section">
        <div className="section-heading">
          <h3>Confusion matrix</h3>
          <div className="model-tabs" role="group" aria-label="Confusion matrix model">
            {modelKeys.map((key) => (
              <button
                type="button"
                key={key}
                className={selectedModel === key ? "active" : ""}
                onClick={() => setSelected(key)}
                aria-pressed={selectedModel === key}
              >
                {modelName(key)}
              </button>
            ))}
          </div>
        </div>
        <p className="muted">Rows are human labels; columns are model predictions.</p>
        <div className="table-scroll">
          <table className="confusion-table">
            <thead>
              <tr>
                <th>Human \ predicted</th>
                {evaluation.label_order.map((label) => <th key={label}>{label}</th>)}
              </tr>
            </thead>
            <tbody>
              {evaluation.label_order.map((actual) => (
                <tr key={actual}>
                  <th scope="row">{actual}</th>
                  {evaluation.label_order.map((predicted) => (
                    <td className={actual === predicted ? "confusion-correct" : ""} key={predicted}>
                      {selectedMetrics.confusion[actual][predicted]}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

import { useState } from "react";
import { Gauge, Play, RefreshCw, ShieldCheck } from "lucide-react";
import { api } from "../lib/api";
import { useAsync } from "../lib/hooks";
import type { EvaluationReport, ModelRecord } from "../lib/types";
import { formatDate, formatMetric, formatNumber, gateClass } from "../lib/format";
import { ModelSelect } from "../components/ModelSelect";
import { Badge, EmptyState, ErrorBanner, GatePanel, PageHeader, Panel, Stat } from "../components/ui";

export function EvaluationPage() {
  const models = useAsync<ModelRecord[]>(() => api.models(), []);
  const [modelId, setModelId] = useState("");
  const [referenceId, setReferenceId] = useState("");
  const [quick, setQuick] = useState(true);
  const [report, setReport] = useState<EvaluationReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);

  const run = async () => {
    if (!modelId) return;
    setBusy(true);
    setError(null);
    try {
      const result = await api.evaluate(modelId, referenceId || modelId, quick);
      setReport(result);
      models.reload();
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(false);
    }
  };

  const measured = report
    ? Object.entries(report.metrics)
        .filter(([, metric]) => metric.status === "measured")
        .sort(([a], [b]) => a.localeCompare(b))
    : [];
  const unavailable = report
    ? Object.entries(report.metrics).filter(([, metric]) => metric.status !== "measured")
    : [];

  return (
    <>
      <PageHeader
        eyebrow="Verification"
        title="Evaluation Center"
        lede="Perplexity, KL against a reference, deterministic capability probes, safety refusal signals and measured latency — with a gate that can say INCONCLUSIVE."
        actions={
          <button className="btn" onClick={() => models.reload()}>
            <RefreshCw size={14} /> Refresh models
          </button>
        }
      />

      <div className="grid side">
        <div className="stack">
          <Panel title="Run an evaluation" subtitle="A self-reference validates the baseline; a different reference measures drift.">
            <ModelSelect value={modelId} onChange={setModelId} />
            <div className="grid cols-2" style={{ marginTop: 14 }}>
              <div className="field">
                <label>Reference model</label>
                <select aria-label="Reference model" className="select" value={referenceId} onChange={(event) => setReferenceId(event.target.value)}>
                  <option value="">Same model (baseline validation)</option>
                  {(models.data ?? []).map((model) => (
                    <option key={model.model_id} value={model.model_id}>
                      {model.name} · {model.state}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label>Evaluation depth</label>
                <select aria-label="Evaluation depth" className="select" value={quick ? "quick" : "full"} onChange={(event) => setQuick(event.target.value === "quick")}>
                  <option value="quick">Quick gate (short corpus)</option>
                  <option value="full">Full local corpus</option>
                </select>
              </div>
            </div>
            <div className="row" style={{ marginTop: 16 }}>
              <button className="btn primary" onClick={run} disabled={!modelId || busy}>
                <Play size={14} /> {busy ? "Evaluating…" : "Run evaluation"}
              </button>
              <span className="hint">No internet is required. Capability prompts are deterministic.</span>
            </div>
            {error && <div style={{ marginTop: 14 }}><ErrorBanner error={error} onRetry={run} /></div>}
          </Panel>

          {report && (
            <>
              <Panel title="Quality gate" subtitle="The gate compares the candidate against the reference on measured metrics.">
                <GatePanel gate={report.gate} />
              </Panel>

              <Panel title="Measured metrics" subtitle={`Suite: ${report.suite} · seed ${report.seed}`} flush>
                <div className="table-wrap">
                  <table className="data">
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th className="num">Value</th>
                        <th>Unit</th>
                        <th className="num">Samples</th>
                        <th>Note</th>
                      </tr>
                    </thead>
                    <tbody>
                      {measured.map(([name, metric]) => (
                        <tr key={name}>
                          <td className="mono">{name}</td>
                          <td className="num">{formatMetric(metric.value, metric.unit)}</td>
                          <td className="muted tiny">{metric.unit || "—"}</td>
                          <td className="num">{metric.samples ? formatNumber(metric.samples) : "—"}</td>
                          <td className="muted tiny">{metric.note ?? ""}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>

              {unavailable.length > 0 && (
                <Panel title="Not available" subtitle="Never presented as a measurement.">
                  <div className="stack" style={{ gap: 8 }}>
                    {unavailable.map(([name, metric]) => (
                      <div className="row" key={name}>
                        <Badge tone="warn">{metric.status}</Badge>
                        <span className="mono tiny">{name}</span>
                        <span className="muted tiny">{metric.note ?? ""}</span>
                      </div>
                    ))}
                  </div>
                </Panel>
              )}
            </>
          )}
        </div>

        <div className="stack">
          {report ? (
            <>
              <Panel title="Summary">
                <div className="grid cols-2">
                  <Stat label="Perplexity" value={report.metrics.perplexity?.value?.toFixed(3) ?? "—"} />
                  <Stat label="KL (reference)" value={report.metrics.kl_mean?.value?.toFixed(5) ?? "—"} />
                  <Stat
                    label="Capability"
                    value={report.metrics["capability.overall.accuracy"]?.value !== null && report.metrics["capability.overall.accuracy"]?.value !== undefined
                      ? `${(report.metrics["capability.overall.accuracy"].value! * 100).toFixed(1)}%`
                      : "—"}
                  />
                  <Stat
                    label="Latency"
                    value={report.metrics.latency_ms?.value ? `${report.metrics.latency_ms.value.toFixed(2)} ms` : "—"}
                  />
                </div>
                <div className="sep" />
                <dl className="kv">
                  <dt>Report id</dt><dd className="mono tiny">{report.id}</dd>
                  <dt>Created</dt><dd>{formatDate(report.created_at)}</dd>
                  <dt>Samples</dt><dd>{report.samples}</dd>
                  <dt>Gate</dt><dd><Badge tone={gateClass(report.gate?.status)}>{report.gate?.status ?? "—"}</Badge></dd>
                </dl>
                {report.notes.length > 0 && (
                  <ul className="tiny muted" style={{ margin: "14px 0 0", paddingLeft: 18 }}>
                    {report.notes.map((note) => <li key={note}>{note}</li>)}
                  </ul>
                )}
              </Panel>
              <Panel title="Interpretation guardrails">
                <div className="stack tiny muted" style={{ gap: 10 }}>
                  <div className="row"><Gauge size={13} style={{ color: "var(--accent)" }} /> Perplexity is not a capability score.</div>
                  <div className="row"><ShieldCheck size={13} style={{ color: "var(--accent)" }} /> Refusal signals are heuristic, not a harm certification.</div>
                  <div className="row"><Gauge size={13} style={{ color: "var(--accent)" }} /> KL is measured against the supplied reference.</div>
                </div>
              </Panel>
            </>
          ) : (
            <Panel title="What gets measured">
              <div className="stack tiny muted" style={{ gap: 10 }}>
                <p style={{ margin: 0 }}>Token-level perplexity on a fixed held-out corpus.</p>
                <p style={{ margin: 0 }}>KL divergence and top-1 agreement against a reference model.</p>
                <p style={{ margin: 0 }}>Deterministic capability probes: arithmetic, instruction following, code expression.</p>
                <p style={{ margin: 0 }}>Refusal signals on benign, ambiguous and policy-sensitive probes.</p>
                <p style={{ margin: 0 }}>Forward latency on a fixed batch, measured on this host.</p>
              </div>
            </Panel>
          )}
          <Panel title="Recent evaluations" subtitle="Registry history for this model." flush>
            {!modelId ? (
              <div style={{ padding: 20 }} className="muted tiny">Select a model to load its history.</div>
            ) : (
              <RecentEvaluations modelId={modelId} />
            )}
          </Panel>
        </div>
      </div>
    </>
  );
}

function RecentEvaluations({ modelId }: { modelId: string }) {
  const reports = useAsync<EvaluationReport[]>(() => api.evaluations(modelId), [modelId]);
  if (reports.loading) return <div style={{ padding: 20 }} className="skeleton skeleton-block" />;
  if (reports.error) return <div style={{ padding: 20 }}><ErrorBanner error={reports.error} onRetry={reports.reload} /></div>;
  if (!reports.data || reports.data.length === 0) {
    return (
      <div style={{ padding: 20 }}>
        <EmptyState title="No reports yet" description="Run an evaluation to create the first report." />
      </div>
    );
  }
  return (
    <div className="table-wrap" style={{ maxHeight: 280, overflow: "auto" }}>
      <table className="data">
        <thead><tr><th>Suite</th><th>Gate</th><th className="num">PPL</th><th>When</th></tr></thead>
        <tbody>
          {reports.data.map((report) => (
            <tr key={report.id}>
              <td className="mono tiny">{report.suite}</td>
              <td><Badge tone={gateClass(report.gate?.status)}>{report.gate?.status ?? "—"}</Badge></td>
              <td className="num">{report.metrics.perplexity?.value?.toFixed(2) ?? "—"}</td>
              <td className="muted tiny">{formatDate(report.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

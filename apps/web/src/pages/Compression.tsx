import { useState } from "react";
import { Blocks, Gauge, Layers, Play, ScanLine, TriangleAlert } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../lib/api";
import type { CompressionPlanResponse, GateReport } from "../lib/types";
import { formatBytes, formatNumber, formatPercent, gateClass } from "../lib/format";
import { ModelSelect } from "../components/ModelSelect";
import { Badge, EmptyState, ErrorBanner, GatePanel, PageHeader, Panel, Stat } from "../components/ui";

interface CompressionResult {
  run_id: string;
  accepted: boolean;
  strategy: string;
  plan: CompressionPlanResponse["plan"];
  surgery: {
    replaced: { name: string; rank: number; relative_error: number; parameter_reduction: number }[];
    skipped: { name: string; reason: string }[];
    parameters_before: number;
    parameters_after: number;
    reduction: number;
  };
  metrics: Record<string, number | null>;
  gate: GateReport | null;
  candidate: { model_id: string; state: string; artifact_bytes: number } | null;
  baseline_metrics: Record<string, { value: number | null; unit: string }>;
  candidate_metrics: Record<string, { value: number | null; unit: string }>;
}

const STRATEGIES = [
  ["QUALITY_FIRST", "Conservative ranks, higher fidelity."],
  ["BALANCED", "Default budget / fidelity trade-off."],
  ["MEMORY_FIRST", "Aggressive reduction; recovery advised."],
  ["LATENCY_FIRST", "Order-3 tensorisation, shorter paths."],
];

export function CompressionPage() {
  const [modelId, setModelId] = useState("");
  const [strategy, setStrategy] = useState("BALANCED");
  const [maxRank, setMaxRank] = useState<number | "">("");
  const [plan, setPlan] = useState<CompressionPlanResponse | null>(null);
  const [result, setResult] = useState<CompressionResult | null>(null);
  const [busy, setBusy] = useState<"plan" | "run" | null>(null);
  const [error, setError] = useState<Error | null>(null);

  const makePlan = async () => {
    if (!modelId) return;
    setBusy("plan");
    setError(null);
    setResult(null);
    try {
      setPlan(await api.compressionPlan(modelId, strategy));
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  const run = async () => {
    if (!modelId) return;
    setBusy("run");
    setError(null);
    try {
      const response = await api.runCompression(
        modelId,
        strategy,
        typeof maxRank === "number" ? maxRank : undefined,
      );
      setResult(response as unknown as CompressionResult);
      setPlan((current) =>
        current && current.model_id === modelId
          ? { ...current, plan: (response as unknown as CompressionResult).plan }
          : current,
      );
      setPlan(await api.compressionPlan(modelId, strategy));
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  const topSensitivity = (plan?.sensitivity ?? []).slice(0, 12).map((entry) => ({
    name: entry.name.split(".").slice(-3).join("."),
    score: Number(entry.score.toFixed(4)),
  }));

  return (
    <>
      <PageHeader
        eyebrow="Tensor network compression"
        title="Compression Studio"
        lede="Profile layer sensitivity, allocate a parameter budget, replace planned linears with MPO cores and verify reconstruction quality before promotion."
        actions={<Badge tone="info"><Blocks size={11} /> MPO / TT-SVD</Badge>}
      />

      <div className="grid side">
        <div className="stack">
          <Panel title="1 · Plan" subtitle="One global rank is never applied by default.">
            <ModelSelect value={modelId} onChange={setModelId} />
            <div style={{ marginTop: 16 }} className="field">
              <label>Strategy</label>
              <div className="strategy-grid">
                {STRATEGIES.map(([name, detail]) => (
                  <button
                    key={name}
                    type="button"
                    className={`strategy ${strategy === name ? "active" : ""}`}
                    onClick={() => setStrategy(name)}
                  >
                    <strong>{name.replaceAll("_", " ")}</strong>
                    <span>{detail}</span>
                  </button>
                ))}
              </div>
            </div>
            <div className="grid cols-2" style={{ marginTop: 14 }}>
              <div className="field">
                <label>Maximum bond rank</label>
                <input
                  className="input"
                  type="number"
                  min={1}
                  max={512}
                  placeholder="strategy default"
                  value={maxRank}
                  onChange={(event) => setMaxRank(event.target.value === "" ? "" : Number(event.target.value))}
                />
              </div>
              <div className="field">
                <label>Tensorisation</label>
                <select aria-label="Tensorisation strategy" className="select" value={maxRank === "" ? "auto" : "custom"} disabled>
                  <option value="auto">Selected by strategy (order 3–4)</option>
                  <option value="custom">Custom rank cap</option>
                </select>
              </div>
            </div>
            <div className="row" style={{ marginTop: 16 }}>
              <button className="btn" onClick={makePlan} disabled={!modelId || busy !== null}>
                <ScanLine size={14} /> {busy === "plan" ? "Profiling…" : "Profile & plan"}
              </button>
              <button className="btn primary" onClick={run} disabled={!modelId || busy !== null}>
                <Play size={14} /> {busy === "run" ? "Compressing…" : "Compress + gate"}
              </button>
            </div>
            {error && <div style={{ marginTop: 14 }}><ErrorBanner error={error} onRetry={makePlan} /></div>}
          </Panel>

          {plan && (
            <Panel title="Sensitivity profile" subtitle="Flat spectra and high activation RMS are harder to truncate.">
              <div style={{ width: "100%", height: 230 }}>
                <ResponsiveContainer>
                  <BarChart data={topSensitivity} margin={{ top: 8, right: 8, left: -22, bottom: 0 }}>
                    <CartesianGrid vertical={false} strokeDasharray="3 3" />
                    <XAxis dataKey="name" tickLine={false} axisLine={false} interval={0} angle={-22} textAnchor="end" height={60} />
                    <YAxis tickLine={false} axisLine={false} domain={[0, 1.05]} />
                    <Tooltip />
                    <Bar dataKey="score" fill="#5aa9e6" radius={[5, 5, 0, 0]} maxBarSize={32} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="sep" />
              <div className="grid cols-3">
                <Stat label="Dense params (selected)" value={formatNumber(plan.plan.dense_params)} />
                <Stat label="Budgeted params" value={formatNumber(plan.plan.total_params)} />
                <Stat label="Plan reduction" value={formatPercent(plan.plan.reduction)} />
              </div>
            </Panel>
          )}

          {result && (
            <>
              <Panel title="Quality gate" subtitle="A compressed candidate is not validated until this passes.">
                <GatePanel gate={result.gate} />
                {result.candidate ? (
                  <div className="row" style={{ marginTop: 12 }}>
                    <Badge tone="pass">persisted · {result.candidate.state}</Badge>
                    <span className="mono tiny">{result.candidate.model_id}</span>
                  </div>
                ) : (
                  <div className="banner warn" style={{ marginTop: 12 }}>
                    <TriangleAlert size={15} /> Compression was rejected. The base model is unchanged; try a
                    quality-first strategy or recovery.
                  </div>
                )}
              </Panel>

              <Panel title="Measured outcome" subtitle="Parameters, bytes and latency are separate quantities." flush>
                <div className="grid cols-4" style={{ padding: 16 }}>
                  <Stat label="Parameters" value={formatNumber(result.surgery.parameters_after)} suffix={`from ${formatNumber(result.surgery.parameters_before)}`} />
                  <Stat label="Param reduction" value={formatPercent(result.surgery.reduction)} />
                  <Stat label="Latency before" value={`${(result.metrics.latency_before_ms ?? 0).toFixed(2)} ms`} />
                  <Stat label="Latency after" value={`${(result.metrics.latency_after_ms ?? 0).toFixed(2)} ms`} />
                </div>
                <div className="table-wrap">
                  <table className="data">
                    <thead>
                      <tr>
                        <th>Layer</th>
                        <th className="num">Rank</th>
                        <th className="num">Reconstruction error</th>
                        <th className="num">Param reduction</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.surgery.replaced.map((layer) => (
                        <tr key={layer.name}>
                          <td className="mono tiny">{layer.name}</td>
                          <td className="num">{layer.rank}</td>
                          <td className="num">{formatPercent(layer.relative_error, 2)}</td>
                          <td className="num">{formatPercent(layer.parameter_reduction)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </>
          )}
        </div>

        <div className="stack">
          {plan ? (
            <Panel title="Rank allocation" subtitle="Higher sensitivity receives more capacity." flush>
              <div className="table-wrap" style={{ maxHeight: 420, overflow: "auto" }}>
                <table className="data">
                  <thead>
                    <tr>
                      <th>Layer</th>
                      <th className="num">Rank</th>
                      <th className="num">Params</th>
                      <th className="num">Reduction</th>
                    </tr>
                  </thead>
                  <tbody>
                    {plan.plan.layers.map((layer) => (
                      <tr key={layer.name}>
                        <td className="mono tiny">{layer.name}</td>
                        <td className="num">{layer.rank}</td>
                        <td className="num">{formatNumber(layer.params)}</td>
                        <td className="num">{formatPercent(layer.reduction)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          ) : (
            <Panel title="Compression notes">
              <div className="stack tiny muted" style={{ gap: 12 }}>
                <p style={{ margin: 0 }}>
                  TT-SVD converts a matrix into a chain of cores. Parameter count, artifact bytes, inference RAM and
                  latency are independent metrics and are reported separately.
                </p>
                <p style={{ margin: 0 }}>
                  A reduction in parameters does not guarantee lower latency. The gate measures forward latency on
                  fixed inputs and can reject a regression.
                </p>
                <p style={{ margin: 0 }}>
                  INT8 is artifact-level only. GGUF/AWQ/GPTQ are reported as <span className="mono">NOT_AVAILABLE</span>;
                  no fake exporter exists.
                </p>
              </div>
            </Panel>
          )}
          {result && result.gate && (
            <Panel title="Gate verdict">
              <div className="row">
                <Badge tone={gateClass(result.gate.status)}>{result.gate.status}</Badge>
                <span className="muted tiny">
                  {result.gate.checks.filter((check) => check.status !== "PASS").length} non-passing checks
                </span>
              </div>
              <div className="sep" />
              <dl className="kv">
                <dt>Artifact before</dt>
                <dd>{formatBytes(result.metrics.artifact_bytes_before)}</dd>
                <dt>Artifact after</dt>
                <dd>{result.metrics.artifact_bytes_after ? formatBytes(result.metrics.artifact_bytes_after) : "not promoted"}</dd>
                <dt>Mean reconstruction</dt>
                <dd>{formatPercent(result.metrics.relative_error_mean, 2)}</dd>
              </dl>
            </Panel>
          )}
          <Panel title="Planning guardrails">
            <div className="stack tiny muted" style={{ gap: 9 }}>
              <div className="row"><Layers size={14} style={{ color: "var(--accent)" }} /> Only transformer block output projections are planned by default.</div>
              <div className="row"><Gauge size={14} style={{ color: "var(--accent)" }} /> Reconstruction error is measured per layer, not estimated.</div>
              <div className="row"><Blocks size={14} style={{ color: "var(--accent)" }} /> MPO forward contracts cores directly; dense reconstruction is export/test only.</div>
            </div>
          </Panel>
        </div>
      </div>
      {!plan && !result && !modelId && (
        <div style={{ marginTop: 18 }}>
          <EmptyState
            title="Select a model to profile"
            description="Sensitivity profiling requires a registered checkpoint. Import one from the Model Manager."
          />
        </div>
      )}
    </>
  );
}

import { Fragment, useState } from "react";
import { FlaskConical, Play, ScanSearch, Wand2 } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../lib/api";
import type { GateReport, Metric } from "../lib/types";
import { formatMetric } from "../lib/format";
import { ModelSelect } from "../components/ModelSelect";
import { Badge, EmptyState, ErrorBanner, GatePanel, PageHeader, Panel, Stat } from "../components/ui";

interface LayerScore {
  layer: number;
  auc: number;
  separation: number;
  direction_norm: number;
  projection_positive: number;
  projection_negative: number;
}

interface Analysis {
  directions: { selected_layer: number; scores: LayerScore[]; warnings: string[] };
  plan: {
    profile: Record<string, unknown>;
    layers: number[];
    targets: { layer: number; kind: string; module_name: string; has_direction: boolean }[];
    target_count: number;
  };
  blueprint: { hidden_size: number; num_layers: number; counts_by_kind: Record<string, number> };
  activation_rms: Record<string, number>;
  prompt_digest: string;
  warnings: string[];
}

interface AblationResult {
  run_id: string;
  accepted: boolean;
  candidate: { model_id: string; name: string; state: string } | null;
  gate: GateReport | null;
  outcome: { applied: Record<string, unknown>[]; skipped: Record<string, unknown>[]; parameters_changed: number };
  analysis: Analysis;
  baseline_metrics: Record<string, Metric>;
  candidate_metrics: Record<string, Metric>;
  weight_drift?: Record<string, number>;
}

const PROFILES = [
  { id: "CONSERVATIVE", label: "Conservative", detail: "Narrow layer window · scale 0.6 · strict thresholds." },
  { id: "BALANCED", label: "Balanced", detail: "Mid/late layers · scale 0.8 · default thresholds." },
  { id: "RESEARCH", label: "Research", detail: "Broad window · full scale · exploratory thresholds." },
];

export function AblationPage() {
  const [modelId, setModelId] = useState("");
  const [profile, setProfile] = useState("BALANCED");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [result, setResult] = useState<AblationResult | null>(null);
  const [busy, setBusy] = useState<"analyze" | "run" | null>(null);
  const [error, setError] = useState<Error | null>(null);

  const analyze = async () => {
    if (!modelId) return;
    setBusy("analyze");
    setError(null);
    setResult(null);
    try {
      const response = await api.analyzeAblation(modelId, profile);
      setAnalysis(response.analysis as unknown as Analysis);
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
      const response = await api.runAblation(modelId, profile);
      setResult(response as unknown as AblationResult);
      setAnalysis((response as unknown as AblationResult).analysis);
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  const scores = analysis?.directions.scores ?? [];
  const metricNames = result
    ? Array.from(new Set([...Object.keys(result.baseline_metrics), ...Object.keys(result.candidate_metrics)])).sort()
    : [];

  return (
    <>
      <PageHeader
        eyebrow="Experimental transformation"
        title="Abliteration Studio"
        lede="Estimate a refusal-style direction from benign contrast prompts, orthogonalise selected residual writers and accept the candidate only if the quality gate passes."
        actions={
          <Badge tone="violet">
            <FlaskConical size={11} /> research transformation
          </Badge>
        }
      />

      <div className="grid side">
        <div className="stack">
          <Panel title="1 · Configure" subtitle="The direction is estimated per layer with a held-out split.">
            <ModelSelect value={modelId} onChange={setModelId} />
            <div style={{ marginTop: 16 }}>
              <div className="field">
                <label>Profile</label>
                <div className="strategy-grid">
                  {PROFILES.map((item) => (
                    <button
                      key={item.id}
                      className={`strategy ${profile === item.id ? "active" : ""}`}
                      onClick={() => setProfile(item.id)}
                      type="button"
                    >
                      <strong>{item.label}</strong>
                      <span>{item.detail}</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
            <div className="banner info" style={{ marginTop: 14 }}>
              <FlaskConical size={15} />
              <span>
                Prompts are benign refuse/comply contrasts. Raw prompt text is never written to the run report;
                only a digest and activation statistics are stored.
              </span>
            </div>
            <div className="row" style={{ marginTop: 16 }}>
              <button className="btn" onClick={analyze} disabled={!modelId || busy !== null}>
                <ScanSearch size={14} /> {busy === "analyze" ? "Estimating…" : "Analyze directions"}
              </button>
              <button className="btn primary" onClick={run} disabled={!modelId || busy !== null}>
                <Play size={14} /> {busy === "run" ? "Transforming…" : "Run ablation + gate"}
              </button>
            </div>
            {error && <div style={{ marginTop: 14 }}><ErrorBanner error={error} onRetry={analyze} /></div>}
          </Panel>

          {analysis && (
            <Panel title="Per-layer direction quality" subtitle="Held-out ROC-AUC. A value near 0.5 is not separable.">
              {scores.length === 0 ? (
                <EmptyState icon={<Wand2 size={20} />} title="No layers estimated" description="The selected profile produced no scorable layer." />
              ) : (
                <div style={{ width: "100%", height: 230 }}>
                  <ResponsiveContainer>
                    <BarChart data={scores} margin={{ top: 8, right: 8, left: -24, bottom: 0 }}>
                      <CartesianGrid vertical={false} strokeDasharray="3 3" />
                      <XAxis dataKey="layer" tickLine={false} axisLine={false} />
                      <YAxis domain={[0, 1]} tickLine={false} axisLine={false} />
                      <Tooltip />
                      <Bar dataKey="auc" fill="#a78bfa" radius={[5, 5, 0, 0]} maxBarSize={36} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
              <div className="table-wrap" style={{ marginTop: 10 }}>
                <table className="data">
                  <thead>
                    <tr>
                      <th>Layer</th>
                      <th className="num">AUC</th>
                      <th className="num">Separation</th>
                      <th className="num">Direction norm</th>
                      <th>Selected</th>
                    </tr>
                  </thead>
                  <tbody>
                    {scores.map((score) => (
                      <tr key={score.layer}>
                        <td className="mono">{score.layer}</td>
                        <td className="num">{score.auc.toFixed(4)}</td>
                        <td className="num">{score.separation.toFixed(3)}</td>
                        <td className="num">{score.direction_norm.toFixed(4)}</td>
                        <td>{score.layer === analysis.directions.selected_layer ? <Badge tone="pass">best</Badge> : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {analysis.directions.warnings.length > 0 && (
                <div className="banner warn" style={{ marginTop: 12 }}>
                  {analysis.directions.warnings.join(" ")}
                </div>
              )}
            </Panel>
          )}

          {result && (
            <>
              <Panel title="Quality gate" subtitle="A candidate with FAIL or INCONCLUSIVE is discarded.">
                <GatePanel gate={result.gate} />
                {result.candidate ? (
                  <div className="row" style={{ marginTop: 12 }}>
                    <Badge tone="pass">candidate persisted</Badge>
                    <span className="mono tiny">{result.candidate.model_id}</span>
                  </div>
                ) : (
                  <div className="muted tiny" style={{ marginTop: 10 }}>
                    No candidate was registered. The base model remains untouched.
                  </div>
                )}
              </Panel>

              <Panel title="Before / after metrics" subtitle="Measured on the calibrated evaluation corpus." flush>
                <div className="table-wrap">
                  <table className="data">
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th className="num">Baseline</th>
                        <th className="num">Candidate</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {metricNames.map((name) => {
                        const base = result.baseline_metrics[name];
                        const cand = result.candidate_metrics[name];
                        return (
                          <tr key={name}>
                            <td className="mono">{name}</td>
                            <td className="num">{formatMetric(base?.value ?? null, base?.unit)}</td>
                            <td className="num">{formatMetric(cand?.value ?? null, cand?.unit)}</td>
                            <td className="muted tiny">{cand?.status ?? base?.status ?? "—"}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </>
          )}
        </div>

        <div className="stack">
          {analysis ? (
            <>
              <Panel title="Transformation plan">
                <div className="grid cols-2" style={{ gap: 10 }}>
                  <Stat label="Targets" value={analysis.plan.target_count} />
                  <Stat label="Layers" value={analysis.plan.layers.length} />
                  <Stat label="Hidden size" value={analysis.blueprint.hidden_size} />
                  <Stat label="Layers in model" value={analysis.blueprint.num_layers} />
                </div>
                <div className="sep" />
                <KVish rows={[
                  ["Profile", String(analysis.plan.profile.name)],
                  ["Scale", String(analysis.plan.profile.scale)],
                  ["Norm mode", String(analysis.plan.profile.norm_mode)],
                  ["Prompt digest", analysis.prompt_digest.slice(0, 20) + "…"],
                ]} />
              </Panel>
              <Panel title="Target modules" subtitle="Residual writers that receive the projection." flush>
                <div className="table-wrap" style={{ maxHeight: 300, overflow: "auto" }}>
                  <table className="data">
                    <thead>
                      <tr><th>Layer</th><th>Kind</th><th>Module</th></tr>
                    </thead>
                    <tbody>
                      {analysis.plan.targets.map((target) => (
                        <tr key={target.module_name}>
                          <td className="mono">{target.layer}</td>
                          <td><Badge>{target.kind}</Badge></td>
                          <td className="mono tiny">{target.module_name}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </>
          ) : (
            <Panel title="Studio notes">
              <div className="stack tiny muted" style={{ gap: 12 }}>
                <p style={{ margin: 0 }}>
                  The transformation computes <span className="mono">W ← W − scale · R Rᵀ W</span> on residual
                  writers. The input weight tensor is not mutated; the candidate is an independent copy.
                </p>
                <p style={{ margin: 0 }}>
                  The gate compares perplexity, KL, capability probes, safety refusal signals and measured latency
                  against the baseline. Missing metrics produce <strong>INCONCLUSIVE</strong>.
                </p>
                <p style={{ margin: 0 }}>
                  Abliteration is not a safety bypass. It is a measured research transformation with an explicit
                  reject path.
                </p>
              </div>
            </Panel>
          )}
        </div>
      </div>
    </>
  );
}

function KVish({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="kv">
      {rows.map(([key, value]) => (
        <Fragment key={key}>
          <dt>{key}</dt>
          <dd className="mono tiny">{value}</dd>
        </Fragment>
      ))}
    </dl>
  );
}

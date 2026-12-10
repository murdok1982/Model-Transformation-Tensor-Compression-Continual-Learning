import { useEffect, useState } from "react";
import { CheckCircle2, Circle, Loader2, Play, Workflow, XCircle } from "lucide-react";
import { api } from "../lib/api";
import { useJob } from "../lib/hooks";
import { formatDate } from "../lib/format";
import { ModelSelect } from "../components/ModelSelect";
import { Badge, ErrorBanner, PageHeader, Panel, Stat } from "../components/ui";

const STAGES = [
  {
    name: "evaluate",
    label: "Baseline evaluation",
    description: "Measure perplexity, capabilities, safety signals and latency.",
    config: null,
  },
  {
    name: "ablate",
    label: "Abliteration",
    description: "Estimate directions, orthogonalise and gate the candidate.",
    config: { profile: "BALANCED" },
  },
  {
    name: "compress",
    label: "Compression",
    description: "Plan ranks, replace linears with MPO cores and gate.",
    config: { strategy: "BALANCED" },
  },
  {
    name: "recover",
    label: "Quality recovery",
    description: "Distil the compressed candidate against its parent.",
    config: { steps: 8 },
  },
  {
    name: "export",
    label: "Export",
    description: "Write an immutable artifact and manifest.",
    config: null,
  },
];

interface StageResult {
  stage: string;
  accepted: boolean;
  result?: Record<string, unknown>;
  error?: { message: string; type: string };
}

export function PipelinePage() {
  const [modelId, setModelId] = useState("");
  const [enabled, setEnabled] = useState<string[]>(["evaluate", "ablate", "compress", "export"]);
  const [profile, setProfile] = useState("BALANCED");
  const [strategy, setStrategy] = useState("BALANCED");
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const { job, error: jobError } = useJob(jobId);

  useEffect(() => {
    if (job?.state === "FAILED" && job.error) {
      setError(new Error(String((job.error as { message?: string }).message ?? "Pipeline failed")));
    }
  }, [job]);

  const toggle = (name: string) => {
    setEnabled((current) =>
      current.includes(name) ? current.filter((item) => item !== name) : [...current, name],
    );
  };

  const run = async () => {
    if (!modelId || enabled.length === 0) return;
    setError(null);
    try {
      const stages = STAGES.filter((stage) => enabled.includes(stage.name)).map((stage) => ({
        name: stage.name,
        config:
          stage.name === "ablate"
            ? { profile }
            : stage.name === "compress"
              ? { strategy }
              : stage.config ?? {},
      }));
      const response = await api.runPipeline(modelId, stages);
      setJobId(response.job_id);
    } catch (err) {
      setError(err as Error);
    }
  };

  const stageResults = (job?.result?.stages as StageResult[] | undefined) ?? [];
  const running = job?.state === "RUNNING" || job?.state === "QUEUED";

  return (
    <>
      <PageHeader
        eyebrow="Automation"
        title="Pipeline editor"
        lede="Compose the transformation lifecycle. Every stage is gated; a failed stage stops the run unless you opt into continuation."
        actions={<Badge tone="info"><Workflow size={11} /> background job</Badge>}
      />

      <div className="grid side">
        <div className="stack">
          <Panel title="1 · Select a model and stages" subtitle="Order is fixed: evaluation → ablation → compression → recovery → export.">
            <ModelSelect value={modelId} onChange={setModelId} />
            <div className="stage-row" style={{ marginTop: 16 }}>
              {STAGES.map((stage) => {
                const active = enabled.includes(stage.name);
                return (
                  <button
                    type="button"
                    key={stage.name}
                    className={`stage-card ${active ? "active" : ""}`}
                    onClick={() => toggle(stage.name)}
                  >
                    <div className="row" style={{ justifyContent: "space-between", marginBottom: 4 }}>
                      <strong>{stage.label}</strong>
                      {active ? <CheckCircle2 size={14} style={{ color: "var(--accent)" }} /> : <Circle size={14} className="faint" />}
                    </div>
                    <span>{stage.description}</span>
                  </button>
                );
              })}
            </div>
            <div className="grid cols-2" style={{ marginTop: 16 }}>
              <div className="field">
                <label>Abliteration profile</label>
                <select aria-label="Abliteration profile" className="select" value={profile} onChange={(event) => setProfile(event.target.value)}>
                  <option value="CONSERVATIVE">Conservative</option>
                  <option value="BALANCED">Balanced</option>
                  <option value="RESEARCH">Research</option>
                </select>
              </div>
              <div className="field">
                <label>Compression strategy</label>
                <select aria-label="Compression strategy" className="select" value={strategy} onChange={(event) => setStrategy(event.target.value)}>
                  <option value="QUALITY_FIRST">Quality first</option>
                  <option value="BALANCED">Balanced</option>
                  <option value="MEMORY_FIRST">Memory first</option>
                  <option value="LATENCY_FIRST">Latency first</option>
                </select>
              </div>
            </div>
            <div className="row" style={{ marginTop: 16 }}>
              <button className="btn primary" onClick={run} disabled={!modelId || enabled.length === 0 || running}>
                {running ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
                {running ? "Running…" : "Run pipeline"}
              </button>
              <span className="hint">The runner uses the local job pool; the UI polls the job.</span>
            </div>
            {(error || jobError) && (
              <div style={{ marginTop: 14 }}>
                <ErrorBanner error={(error ?? jobError) as Error} onRetry={run} />
              </div>
            )}
          </Panel>

          <Panel title="2 · Execution" subtitle="Stage results are recorded even when a later stage fails.">
            {!job ? (
              <div className="empty">
                <div className="empty-icon"><Workflow size={20} /></div>
                <h3>No run yet</h3>
                <p>Select stages and start the pipeline. Progress is reported by the local job manager.</p>
              </div>
            ) : (
              <div className="stack">
                <div className="grid cols-3">
                  <Stat label="Job" value={<span className="mono" style={{ fontSize: 14 }}>{job.id}</span>} />
                  <Stat label="State" value={<Badge tone={job.state === "SUCCEEDED" ? "pass" : job.state === "FAILED" ? "fail" : "warn"}>{job.state}</Badge>} />
                  <Stat label="Progress" value={`${(job.progress * 100).toFixed(0)}%`} />
                </div>
                <div className="timeline">
                  {STAGES.filter((stage) => enabled.includes(stage.name)).map((stage) => {
                    const result = stageResults.find((item) => item.stage === stage.name);
                    const status = result ? (result.accepted ? "done" : "fail") : running ? "active" : "";
                    return (
                      <div className={`timeline-item ${status}`} key={stage.name}>
                        <div className="spread">
                          <strong style={{ fontSize: 12.5 }}>{stage.label}</strong>
                          {result ? (
                            result.accepted ? (
                              <Badge tone="pass"><CheckCircle2 size={10} /> accepted</Badge>
                            ) : (
                              <Badge tone="fail"><XCircle size={10} /> rejected</Badge>
                            )
                          ) : running ? (
                            <Badge tone="warn">pending</Badge>
                          ) : (
                            <Badge>not run</Badge>
                          )}
                        </div>
                        <div className="faint tiny">{stage.description}</div>
                        {result?.error && <div className="banner error" style={{ marginTop: 8 }}>{result.error.message}</div>}
                        {result?.result && stage.name === "export" && (
                          <div className="mono tiny" style={{ marginTop: 6 }}>
                            artifact: {String((result.result as { artifact_id?: string }).artifact_id ?? "—")}
                          </div>
                        )}
                        {result?.result && stage.name !== "export" && (
                          <div className="tiny muted" style={{ marginTop: 4 }}>
                            {typeof (result.result as { accepted?: boolean }).accepted === "boolean"
                              ? (result.result as { accepted: boolean }).accepted
                                ? "candidate promoted"
                                : "candidate discarded by gate"
                              : "completed"}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
                {job.finished_at && <div className="faint tiny">Finished {formatDate(job.finished_at)}</div>}
                {job.result && (
                  <div>
                    <h3>Raw result</h3>
                    <pre className="code">{JSON.stringify(job.result, null, 2)}</pre>
                  </div>
                )}
              </div>
            )}
          </Panel>
        </div>

        <div className="stack">
          <Panel title="Pipeline semantics">
            <div className="stack tiny muted" style={{ gap: 11 }}>
              <p style={{ margin: 0 }}>Each stage persists its own run report and registry transformation.</p>
              <p style={{ margin: 0 }}>A stage that fails its gate stops the pipeline by default; the base model is untouched.</p>
              <p style={{ margin: 0 }}>The next stage operates on the promoted candidate, not on an unvalidated in-memory object.</p>
              <p style={{ margin: 0 }}>Export requires a validated or consolidated model.</p>
            </div>
          </Panel>
          <Panel title="Job queue" subtitle="Bounded local workers; no external queue.">
            <dl className="kv">
              <dt>Workers</dt><dd>1–8 (configured)</dd>
              <dt>Transport</dt><dd>in-process thread pool</dd>
              <dt>Progress</dt><dd>polling + event bus</dd>
              <dt>Cancellation</dt><dd>cooperative flag</dd>
            </dl>
          </Panel>
          <Panel title="Safety rail">
            <div className="banner warn">
              The pipeline never bypasses validation to reach export. If compression is rejected, the run stops and
              keeps the last valid checkpoint.
            </div>
          </Panel>
        </div>
      </div>
    </>
  );
}

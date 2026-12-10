import { useState } from "react";
import {
  Anchor,
  BrainCircuit,
  CheckCircle2,
  Database,
  FlaskConical,
  Moon,
  RotateCcw,
  Sun,
  Upload,
} from "lucide-react";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { api } from "../lib/api";
import { useAsync } from "../lib/hooks";
import type { Anchor as AnchorType, GateReport, MemoryStats } from "../lib/types";
import { formatNumber, relativeTime } from "../lib/format";
import { ModelSelect } from "../components/ModelSelect";
import { Badge, ErrorBanner, GatePanel, Meter, PageHeader, Panel, Stat } from "../components/ui";

const COLORS = ["#3ddc91", "#5aa9e6", "#a78bfa", "#e8b44a", "#f0605c", "#6ff0b2", "#8fa39a", "#c9d8d0"];

export function ContinualLabPage() {
  return <ContinualPage />;
}

export function ContinualPage() {
  const memory = useAsync<MemoryStats>(() => api.memory(), []);
  const anchors = useAsync<AnchorType[]>(() => api.anchors(), []);
  const [modelId, setModelId] = useState("");
  const [rank, setRank] = useState(4);
  const [steps, setSteps] = useState(12);
  const [groupSize, setGroupSize] = useState(4);
  const [prompt, setPrompt] = useState("");
  const [solution, setSolution] = useState("");
  const [domain, setDomain] = useState("mathematics");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [wakeReport, setWakeReport] = useState<Record<string, unknown> | null>(null);
  const [sleepReport, setSleepReport] = useState<Record<string, unknown> | null>(null);
  const [fisherReport, setFisherReport] = useState<Record<string, unknown> | null>(null);
  const [rollbackReport, setRollbackReport] = useState<Record<string, unknown> | null>(null);

  const refresh = () => {
    memory.reload();
    anchors.reload();
  };

  const addExperience = async () => {
    setBusy("experience");
    setError(null);
    try {
      await api.addExperience(prompt, solution, domain);
      setPrompt("");
      setSolution("");
      refresh();
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  const runWake = async () => {
    if (!modelId) return;
    setBusy("wake");
    setError(null);
    try {
      setWakeReport(await api.wake(modelId, groupSize));
      refresh();
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  const runSleep = async () => {
    if (!modelId) return;
    setBusy("sleep");
    setError(null);
    try {
      setSleepReport(await api.sleep(modelId, rank, steps));
      refresh();
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  const runFisher = async () => {
    if (!modelId) return;
    setBusy("fisher");
    setError(null);
    try {
      setFisherReport(await api.fisher(modelId));
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  const runRollback = async () => {
    if (!modelId) return;
    setBusy("rollback");
    setError(null);
    try {
      setRollbackReport(await api.rollback(modelId));
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  const anchorData = Object.entries(anchors.data?.reduce<Record<string, number>>((acc, item) => {
    acc[item.category] = (acc[item.category] ?? 0) + 1;
    return acc;
  }, {}) ?? {}).map(([name, value]) => ({ name, value }));

  const sleepGate = (sleepReport?.gate as GateReport | null | undefined) ?? null;
  const wake = wakeReport?.report as
    | { tasks_processed: number; tasks_in_frontier: number; accepted: number; episodes_added: number; duplicates: number }
    | undefined;
  const sleep = sleepReport?.sleep as
    | { steps: number; loss_start: number; loss_end: number; adapter_parameters: number; trimmed_fraction: number }
    | undefined;

  return (
    <>
      <PageHeader
        eyebrow="CS-CLM · constant-size continual learning"
        title="Continual Learning Lab"
        lede="Collect externally verified experiences, train an ephemeral low-rank adapter, project the delta away from protected subspaces and consolidate only through the regression gate."
        actions={<Badge tone="violet"><BrainCircuit size={11} /> bounded plasticity</Badge>}
      />

      <div className="grid cols-4">
        <Stat
          label="Episodic memory"
          value={`${memory.data?.size ?? 0}/${memory.data?.capacity ?? 0}`}
          foot="hard capacity · stratified eviction"
        />
        <Stat label="Verified" value={formatNumber(memory.data?.verified ?? 0)} foot="external verifier only" />
        <Stat label="Anchors" value={formatNumber(anchors.data?.length ?? 0)} foot="immutable · never model-generated" />
        <Stat
          label="Anchor domains"
          value={Object.keys(anchors.data?.reduce<Record<string, number>>((acc, item) => { acc[item.category] = 1; return acc; }, {}) ?? {}).length}
          foot="language, math, code, safety…"
        />
      </div>

      <div className="grid side" style={{ marginTop: 18 }}>
        <div className="stack">
          <Panel
            title="Cycle controller"
            subtitle="Wake collects; sleep consolidates. Nothing promotes without a gate."
          >
            <ModelSelect value={modelId} onChange={setModelId} />
            <div className="grid cols-3" style={{ marginTop: 14 }}>
              <div className="field">
                <label>Group size (wake)</label>
                <input className="input" type="number" min={1} max={16} value={groupSize} onChange={(event) => setGroupSize(Number(event.target.value))} />
              </div>
              <div className="field">
                <label>LoRA rank</label>
                <input className="input" type="number" min={1} max={64} value={rank} onChange={(event) => setRank(Number(event.target.value))} />
              </div>
              <div className="field">
                <label>Max steps</label>
                <input className="input" type="number" min={1} max={500} value={steps} onChange={(event) => setSteps(Number(event.target.value))} />
              </div>
            </div>
            <div className="row" style={{ marginTop: 16 }}>
              <button className="btn" onClick={runWake} disabled={!modelId || busy !== null}>
                <Sun size={14} /> {busy === "wake" ? "Exploring…" : "Wake cycle"}
              </button>
              <button className="btn primary" onClick={runSleep} disabled={!modelId || busy !== null}>
                <Moon size={14} /> {busy === "sleep" ? "Consolidating…" : "Sleep + quality gate"}
              </button>
              <button className="btn" onClick={runFisher} disabled={!modelId || busy !== null}>
                <FlaskConical size={14} /> Fisher
              </button>
              <button className="btn ghost" onClick={runRollback} disabled={!modelId || busy !== null}>
                <RotateCcw size={14} /> Rollback
              </button>
            </div>
            {error && <div style={{ marginTop: 14 }}><ErrorBanner error={error} onRetry={refresh} /></div>}
            {wake && (
              <div className="banner info" style={{ marginTop: 14 }}>
                <Sun size={15} />
                <span>
                  Wake processed {wake.tasks_processed} tasks · {wake.tasks_in_frontier} in the competence frontier ·
                  {" "}{wake.accepted} verified solutions · {wake.episodes_added} episodes stored
                  {wake.duplicates > 0 ? ` · ${wake.duplicates} duplicates` : ""}.
                </span>
              </div>
            )}
            {rollbackReport && (
              <div className="banner info" style={{ marginTop: 14 }}>
                <RotateCcw size={15} />
                <span>
                  Checkpoint restored as{" "}
                  <span className="mono tiny">{(rollbackReport.restored as { model_id: string }).model_id}</span>.
                  The restored copy has the same SHA-256 as the checkpoint.
                </span>
              </div>
            )}
            {fisherReport && (
              <div className="banner info" style={{ marginTop: 14 }}>
                <FlaskConical size={15} />
                <span>Fisher diagonal stored at <span className="mono tiny">{String(fisherReport.path)}</span>.</span>
              </div>
            )}
          </Panel>

          {sleepReport && (
            <>
              <Panel title="Consolidation gate" subtitle="FAIL or INCONCLUSIVE discards the candidate and leaves the base untouched.">
                <GatePanel gate={sleepGate} />
                {sleepReport.accepted ? (
                  <div className="banner info" style={{ marginTop: 12 }}>
                    <CheckCircle2 size={15} /> Consolidated as{" "}
                    <span className="mono tiny">{(sleepReport.candidate as { model_id: string }).model_id}</span>.
                    Parameter count is unchanged; the adapter was reset.
                  </div>
                ) : (
                  <div className="banner warn" style={{ marginTop: 12 }}>
                    Candidate discarded. The base checkpoint remains authoritative.
                  </div>
                )}
              </Panel>
              {sleep && (
                <Panel title="Sleep telemetry" subtitle="Measured training and merge statistics.">
                  <div className="grid cols-4">
                    <Stat label="Steps" value={sleep.steps} />
                    <Stat label="Adapter params" value={formatNumber(sleep.adapter_parameters)} />
                    <Stat label="Loss start" value={sleep.loss_start.toFixed(4)} />
                    <Stat label="Loss end" value={sleep.loss_end.toFixed(4)} />
                  </div>
                  <div style={{ marginTop: 14 }}>
                    <div className="spread tiny"><span className="muted">Trimmed delta fraction</span><span className="mono">{sleep.trimmed_fraction.toFixed(3)}</span></div>
                    <div style={{ marginTop: 6 }}><Meter value={sleep.trimmed_fraction} tone="warn" /></div>
                  </div>
                </Panel>
              )}
            </>
          )}

          <Panel title="Add a verified experience" subtitle="Human attestation is an external verifier. It is never model-generated.">
            <div className="grid cols-2">
              <div className="field">
                <label>Task prompt</label>
                <input className="input" value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder="What is 12 + 30?" />
              </div>
              <div className="field">
                <label>Verified solution</label>
                <input className="input" value={solution} onChange={(event) => setSolution(event.target.value)} placeholder="42" />
              </div>
              <div className="field">
                <label>Domain</label>
                <select aria-label="Experience domain" className="select" value={domain} onChange={(event) => setDomain(event.target.value)}>
                  <option value="mathematics">mathematics</option>
                  <option value="code">code</option>
                  <option value="language">language</option>
                  <option value="instruction_following">instruction following</option>
                  <option value="target_domain">target domain</option>
                </select>
              </div>
              <div className="field" style={{ justifyContent: "flex-end" }}>
                <button className="btn" onClick={addExperience} disabled={!prompt || !solution || busy !== null}>
                  <Upload size={14} /> Store experience
                </button>
              </div>
            </div>
          </Panel>
        </div>

        <div className="stack">
          <Panel title="Anchor coverage" subtitle="Immutable reference examples across capability domains.">
            {anchorData.length === 0 ? (
              <div className="skeleton skeleton-block" />
            ) : (
              <div style={{ width: "100%", height: 220 }}>
                <ResponsiveContainer>
                  <PieChart>
                    <Pie data={anchorData} dataKey="value" nameKey="name" innerRadius={52} outerRadius={82} paddingAngle={2} stroke="none">
                      {anchorData.map((entry, index) => (
                        <Cell key={entry.name} fill={COLORS[index % COLORS.length]} />
                      ))}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            )}
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              {anchorData.map((entry, index) => (
                <span className="badge" key={entry.name}>
                  <span style={{ width: 7, height: 7, borderRadius: 9, background: COLORS[index % COLORS.length] }} />
                  {entry.name} · {entry.value}
                </span>
              ))}
            </div>
          </Panel>

          <Panel title="Episodic domains" subtitle="Stratified eviction prevents one domain from crowding the buffer.">
            {memory.data && Object.keys(memory.data.domains).length > 0 ? (
              <div className="stack" style={{ gap: 10 }}>
                {Object.entries(memory.data.domains).map(([name, count]) => (
                  <div key={name}>
                    <div className="spread tiny"><span className="mono">{name}</span><span className="muted">{count}</span></div>
                    <div style={{ marginTop: 5 }}>
                      <Meter value={count / Math.max(1, memory.data?.size ?? 1)} />
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="muted tiny">No verified experiences yet. Run wake or add one manually.</div>
            )}
            <div className="sep" />
            <div className="row tiny muted">
              <Database size={13} /> capacity {memory.data?.capacity ?? 0} · oldest {relativeTime(memory.data?.oldest)}
            </div>
          </Panel>

          <Panel title="Why anchors matter" subtitle="From the CS-CLM design.">
            <div className="stack tiny muted" style={{ gap: 10 }}>
              <div className="row"><Anchor size={13} style={{ color: "var(--accent)" }} /> 20–30% real anchors are replayed in every sleep cycle.</div>
              <div className="row"><Anchor size={13} style={{ color: "var(--accent)" }} /> Model-generated anchors are rejected by contract.</div>
              <div className="row"><Anchor size={13} style={{ color: "var(--accent)" }} /> Fisher protects parameters important to past competence.</div>
              <div className="row"><Anchor size={13} style={{ color: "var(--accent)" }} /> OGD projects the delta away from protected activation subspaces.</div>
            </div>
          </Panel>

          <Panel title="Anchors in store" subtitle="Hash-locked JSONL." flush>
            <div className="table-wrap" style={{ maxHeight: 240, overflow: "auto" }}>
              <table className="data">
                <thead><tr><th>Category</th><th>Prompt</th></tr></thead>
                <tbody>
                  {(anchors.data ?? []).slice(0, 20).map((anchor) => (
                    <tr key={anchor.id}>
                      <td><Badge>{anchor.category}</Badge></td>
                      <td className="muted tiny">{anchor.prompt}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
      </div>
    </>
  );
}

import { Link } from "react-router-dom";
import {
  ArrowRight,
  Boxes,
  BrainCircuit,
  Cpu,
  Database,
  Gauge,
  HardDrive,
  MemoryStick,
  PackageOpen,
  Plus,
  ShieldCheck,
  Zap,
} from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../lib/api";
import { useAsync } from "../lib/hooks";
import type { Dashboard } from "../lib/types";
import { formatBytes, formatDate, formatNumber, formatPercent, gateClass, relativeTime } from "../lib/format";
import { AsyncState } from "../components/AsyncState";
import { Badge, EmptyState, Panel, PageHeader, Stat } from "../components/ui";

const STATE_ORDER = [
  "INSPECTED",
  "BASELINE_VALIDATED",
  "ABLITERATED",
  "COMPRESSED",
  "RECOVERED",
  "CONSOLIDATED",
  "VALIDATED",
  "EXPORTED",
  "REJECTED",
  "ROLLED_BACK",
];

const SHORTCUTS = [
  { label: "Model Manager", description: "Import, inspect, version", to: "/models", Icon: Boxes },
  { label: "Compression Studio", description: "Sensitivity → ranks → MPO", to: "/compression", Icon: Zap },
  { label: "Continual Lab", description: "Wake → sleep → consolidate", to: "/continual", Icon: BrainCircuit },
  { label: "Artifact Manager", description: "Hashes, manifests, exports", to: "/artifacts", Icon: PackageOpen },
];

const INVARIANTS = [
  { Icon: ShieldCheck, text: "Safetensors only; pickle rejected" },
  { Icon: HardDrive, text: "Original model is never overwritten" },
  { Icon: MemoryStick, text: "Memory plans refuse impossible jobs" },
  { Icon: Gauge, text: "INCONCLUSIVE blocks promotion" },
];

export function DashboardPage() {
  const dashboard = useAsync<Dashboard>(() => api.dashboard(), []);

  return (
    <>
      <PageHeader
        eyebrow="Command surface"
        title="Model lifecycle at a glance"
        lede="Inspect, transform, compress, verify and consolidate local language models. Every promotion is gated; every artifact is hashed."
        actions={
          <Link className="btn primary" to="/models">
            <Plus size={14} /> Import model
          </Link>
        }
      />
      <AsyncState state={dashboard}>
        {(data) => (
          <>
            <div className="grid cols-4">
              <Stat
                label="Registered models"
                value={formatNumber(data.models)}
                foot={`${Object.keys(data.states).length} lifecycle states in use`}
              />
              <Stat
                label="Artifact footprint"
                value={formatBytes(data.total_bytes)}
                foot="Weights + manifests in the local store"
              />
              <Stat
                label="Average compression"
                value={data.average_compression ? `${data.average_compression.toFixed(2)}×` : "—"}
                foot={
                  data.average_compression
                    ? "Parent bytes ÷ compressed bytes"
                    : "No compressed artifact registered"
                }
              />
              <Stat
                label="Episodic memory"
                value={`${data.memory.size}/${data.memory.capacity}`}
                foot={`${data.memory.verified} externally verified experiences`}
              />
            </div>

            {data.models === 0 ? (
              <div style={{ marginTop: 18 }}>
                <EmptyState
                  icon={<Database size={22} />}
                  title="The forge is empty"
                  description="Import a local safetensors checkpoint. The original files are copied into the store and never modified in place."
                  action={
                    <Link className="btn primary" to="/models">
                      <Plus size={14} /> Import your first model
                    </Link>
                  }
                />
              </div>
            ) : (
              <div className="grid side" style={{ marginTop: 18 }}>
                <Panel
                  title="Lifecycle distribution"
                  subtitle="Counts by registry state. A transformed model is not a validated model."
                >
                  <div style={{ width: "100%", height: 250 }}>
                    <ResponsiveContainer>
                      <BarChart
                        data={STATE_ORDER.filter((state) => (data.states[state] ?? 0) > 0).map((state) => ({
                          state: state.replaceAll("_", " ").toLowerCase(),
                          count: data.states[state] ?? 0,
                        }))}
                        margin={{ top: 8, right: 8, left: -22, bottom: 0 }}
                      >
                        <CartesianGrid vertical={false} strokeDasharray="3 3" />
                        <XAxis dataKey="state" tickLine={false} axisLine={false} interval={0} angle={-18} textAnchor="end" height={50} />
                        <YAxis tickLine={false} axisLine={false} allowDecimals={false} />
                        <Tooltip cursor={{ fill: "rgba(61,220,145,0.05)" }} />
                        <Bar dataKey="count" fill="#3ddc91" radius={[5, 5, 0, 0]} maxBarSize={44} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="row" style={{ marginTop: 14 }}>
                    <Link className="btn sm" to="/ablation">
                      Abliteration <ArrowRight size={12} />
                    </Link>
                    <Link className="btn sm" to="/compression">
                      Compression <ArrowRight size={12} />
                    </Link>
                    <Link className="btn sm" to="/continual">
                      Learning <ArrowRight size={12} />
                    </Link>
                  </div>
                </Panel>

                <Panel title="Hardware" subtitle="Detected at process start; not a benchmark.">
                  <div className="stack" style={{ gap: 14 }}>
                    <div className="row">
                      <Badge tone={data.hardware.cuda_available ? "pass" : "info"}>
                        <Cpu size={11} /> {data.hardware.cuda_available ? "CUDA available" : "CPU only"}
                      </Badge>
                      <Badge>{data.hardware.platform}</Badge>
                    </div>
                    <div>
                      <div className="spread tiny">
                        <span className="muted">System RAM</span>
                        <span className="mono">
                          {data.hardware.ram_available_gib.toFixed(1)} / {data.hardware.ram_total_gib.toFixed(1)} GiB
                        </span>
                      </div>
                      <div style={{ marginTop: 6 }}>
                        <div className="meter">
                          <span
                            style={{
                              width: `${Math.min(100, (data.hardware.ram_available_gib / Math.max(data.hardware.ram_total_gib, 1)) * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                    </div>
                    <dl className="kv">
                      <dt>CPU</dt>
                      <dd className="mono tiny">{data.hardware.cpu}</dd>
                      <dt>Cores</dt>
                      <dd>{data.hardware.logical_cores} logical / {data.hardware.physical_cores} physical</dd>
                      <dt>GPU</dt>
                      <dd>{data.hardware.gpu_name ?? "Not detected"}</dd>
                      <dt>Torch</dt>
                      <dd className="mono">{data.hardware.torch_version}</dd>
                    </dl>
                  </div>
                </Panel>
              </div>
            )}

            <div className="grid side" style={{ marginTop: 18 }}>
              <Panel
                title="Recent evaluations"
                subtitle="Measured metrics only. INCONCLUSIVE is never approval."
                flush
              >
                {data.recent_evaluations.length === 0 ? (
                  <div style={{ padding: 20 }}>
                    <EmptyState
                      icon={<Gauge size={20} />}
                      title="No evaluations yet"
                      description="Validate a baseline or transform a model to produce an evaluation report."
                    />
                  </div>
                ) : (
                  <div className="table-wrap">
                    <table className="data">
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th>Suite</th>
                          <th>Gate</th>
                          <th className="num">Perplexity</th>
                          <th>When</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.recent_evaluations.map((report) => (
                          <tr key={`${report.model_id}-${report.created_at}`}>
                            <td>
                              <div style={{ fontWeight: 550 }}>{report.name}</div>
                              <div className="mono faint tiny">{report.model_id}</div>
                            </td>
                            <td className="muted">{report.suite}</td>
                            <td>
                              <Badge tone={gateClass(report.gate)}>{report.gate ?? "—"}</Badge>
                            </td>
                            <td className="num">{report.perplexity ? report.perplexity.toFixed(2) : "—"}</td>
                            <td className="muted tiny">{relativeTime(report.created_at)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </Panel>

              <div className="stack">
                <Panel title="Pipeline shortcuts" subtitle="Each operation ends at the quality gate.">
                  <div className="stack" style={{ gap: 10 }}>
                    {SHORTCUTS.map(({ label, description, to, Icon }) => (
                      <Link
                        key={label}
                        to={to}
                        className="row"
                        style={{
                          justifyContent: "space-between",
                          padding: "10px 12px",
                          border: "1px solid var(--border)",
                          borderRadius: 10,
                          color: "var(--text)",
                        }}
                      >
                        <span className="row" style={{ gap: 10 }}>
                          <Icon size={15} style={{ color: "var(--accent)" }} />
                          <span>
                            <span style={{ display: "block", fontSize: 12.5, fontWeight: 550 }}>{label}</span>
                            <span className="faint tiny">{description}</span>
                          </span>
                        </span>
                        <ArrowRight size={14} className="faint" />
                      </Link>
                    ))}
                  </div>
                </Panel>

                <Panel title="Safety invariants" subtitle="Enforced by the server, not the UI.">
                  <div className="stack tiny" style={{ gap: 9 }}>
                    {INVARIANTS.map(({ Icon, text }) => (
                      <div className="row" key={text}>
                        <Icon size={14} style={{ color: "var(--accent)" }} />
                        <span className="muted">{text}</span>
                      </div>
                    ))}
                  </div>
                </Panel>
              </div>
            </div>

            <div className="grid side" style={{ marginTop: 18 }}>
              <Panel title="Recent jobs" subtitle="Long operations run in a bounded local pool." flush>
                {data.jobs.length === 0 ? (
                  <div style={{ padding: 20 }} className="muted tiny">
                    No background jobs yet. The pipeline runner uses this queue.
                  </div>
                ) : (
                  <div className="table-wrap">
                    <table className="data">
                      <thead>
                        <tr>
                          <th>Job</th>
                          <th>State</th>
                          <th className="num">Progress</th>
                          <th>Started</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.jobs.map((job) => (
                          <tr key={job.id}>
                            <td>
                              <div>{job.kind}</div>
                              <div className="mono faint tiny">{job.id}</div>
                            </td>
                            <td>
                              <Badge tone={job.state === "SUCCEEDED" ? "pass" : job.state === "FAILED" ? "fail" : "warn"}>
                                {job.state}
                              </Badge>
                            </td>
                            <td className="num">{formatPercent(job.progress, 0)}</td>
                            <td className="muted tiny">{formatDate(job.created_at)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </Panel>
              <Panel title="Compression strategies" subtitle="The planner is budgeted and sensitivity-aware.">
                <div className="stack" style={{ gap: 12 }}>
                  {data.strategies.map((strategy) => (
                    <div key={strategy.name}>
                      <div className="spread">
                        <span style={{ fontSize: 12, fontWeight: 550 }}>{strategy.name.replaceAll("_", " ")}</span>
                        <span className="mono tiny muted">max r{strategy.max_rank}</span>
                      </div>
                      <div className="faint tiny">{strategy.description}</div>
                    </div>
                  ))}
                </div>
              </Panel>
            </div>
          </>
        )}
      </AsyncState>
    </>
  );
}

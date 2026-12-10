import { useState } from "react";
import { Cpu, KeyRound, Save, ShieldCheck, Terminal } from "lucide-react";
import { api, getToken, setToken } from "../lib/api";
import { useAsync } from "../lib/hooks";
import type { AuditEntry, SystemInfo } from "../lib/types";
import { formatDate } from "../lib/format";
import { AsyncState } from "../components/AsyncState";
import { Badge, ErrorBanner, Field, KV, PageHeader, Panel } from "../components/ui";

export function SettingsPage() {
  const system = useAsync<SystemInfo>(() => api.system(), []);
  const audit = useAsync<AuditEntry[]>(() => api.audit(40), []);
  const settings = useAsync<Record<string, unknown>>(() => api.settings(), []);
  const [token, setTokenValue] = useState(getToken());
  const [saved, setSaved] = useState(false);

  const saveToken = () => {
    setToken(token);
    setSaved(true);
    window.setTimeout(() => setSaved(false), 1800);
  };

  return (
    <>
      <PageHeader
        eyebrow="System"
        title="Settings & diagnostics"
        lede="Local-only configuration. No telemetry is sent anywhere; the API binds to 127.0.0.1 unless explicitly changed."
      />
      <AsyncState state={system}>
        {(data) => (
          <div className="grid side">
            <div className="stack">
              <Panel title="Hardware" subtitle="Detected via torch and psutil; no synthetic values.">
                <div className="grid cols-3">
                  <div className="stat">
                    <div className="stat-label">Compute</div>
                    <div className="stat-value" style={{ fontSize: 16 }}>
                      <Cpu size={16} style={{ marginRight: 8, color: "var(--accent)" }} />
                      {data.hardware.cuda_available ? "CUDA" : "CPU"}
                    </div>
                    <div className="stat-foot">{data.hardware.gpu_name ?? data.hardware.cpu}</div>
                  </div>
                  <div className="stat">
                    <div className="stat-label">RAM</div>
                    <div className="stat-value" style={{ fontSize: 16 }}>{data.hardware.ram_available_gib.toFixed(1)} GiB</div>
                    <div className="stat-foot">of {data.hardware.ram_total_gib.toFixed(1)} GiB available</div>
                  </div>
                  <div className="stat">
                    <div className="stat-label">Torch</div>
                    <div className="stat-value" style={{ fontSize: 16 }}>{data.hardware.torch_version}</div>
                    <div className="stat-foot">{data.hardware.platform}</div>
                  </div>
                </div>
                <div className="sep" />
                <KV
                  rows={[
                    ["Device mode", data.device_mode],
                    ["Default dtype", data.dtype],
                    ["Storage root", <span className="mono tiny">{data.storage_root}</span>],
                    ["Network model loading", data.network_enabled ? "enabled" : "disabled"],
                    ["Code verifier", data.code_verifier_enabled ? "enabled" : "disabled"],
                    ["Artifact formats", data.artifact_formats.join(", ")],
                    ["Not available", data.not_available.join(", ")],
                  ]}
                />
              </Panel>

              <Panel title="Quality thresholds" subtitle="Server-side defaults; INCONCLUSIVE blocks promotion.">
                {settings.loading ? (
                  <div className="skeleton skeleton-block" />
                ) : settings.error ? (
                  <ErrorBanner error={settings.error} onRetry={settings.reload} />
                ) : (
                  <pre className="code">{JSON.stringify(settings.data?.thresholds ?? {}, null, 2)}</pre>
                )}
              </Panel>

              <Panel title="Audit log" subtitle="Redacted: prompts, tokens, emails and absolute paths never reach the log." flush>
                {audit.loading ? (
                  <div style={{ padding: 20 }} className="skeleton skeleton-block" />
                ) : audit.error ? (
                  <div style={{ padding: 20 }}><ErrorBanner error={audit.error} onRetry={audit.reload} /></div>
                ) : (audit.data ?? []).length === 0 ? (
                  <div style={{ padding: 20 }} className="muted tiny">No audit entries yet.</div>
                ) : (
                  <div className="log-list" style={{ padding: "8px 16px" }}>
                    {(audit.data ?? []).map((entry, index) => (
                      <div className="log-row" key={`${entry.ts}-${index}`}>
                        <span className="ts">{formatDate(entry.ts)}</span>
                        <span className="act">{entry.action}</span>
                        <span className="muted">{entry.subject}</span>
                        <span style={{ marginLeft: "auto" }} className={entry.outcome === "ok" || entry.outcome === "pass" ? "" : "muted"}>
                          {entry.outcome}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </Panel>
            </div>

            <div className="stack">
              <Panel title="Local API token" subtitle="Optional. If set on the server, every API call must present it.">
                <Field label="Bearer token" hint="Stored in localStorage only. It is never sent to a third party.">
                  <input
                    className="input"
                    type="password"
                    value={token}
                    onChange={(event) => setTokenValue(event.target.value)}
                    placeholder="FORGE_API_TOKEN"
                    autoComplete="off"
                  />
                </Field>
                <div className="row" style={{ marginTop: 12 }}>
                  <button className="btn" onClick={saveToken}>
                    <Save size={14} /> Save locally
                  </button>
                  {saved && <Badge tone="pass">saved</Badge>}
                </div>
                <div className="hint" style={{ marginTop: 10 }}>
                  <KeyRound size={12} /> To enable server-side enforcement, start the API with{" "}
                  <span className="mono">FORGE_API_TOKEN</span> set (minimum 16 characters).
                </div>
              </Panel>

              <Panel title="Capabilities">
                <div className="stack" style={{ gap: 10 }}>
                  <div className="row"><ShieldCheck size={14} style={{ color: "var(--accent)" }} /> <span className="muted tiny">Optional bearer auth, localhost CORS, CSP headers.</span></div>
                  <div className="row"><Terminal size={14} style={{ color: "var(--accent)" }} /> <span className="muted tiny">Verifiers: {data.verifiers.join(", ")}</span></div>
                  <div className="row"><Cpu size={14} style={{ color: "var(--accent)" }} /> <span className="muted tiny">Quantization: {data.quantization_modes.join(", ")}</span></div>
                </div>
                <div className="sep" />
                <h3>Strategies</h3>
                <div className="table-wrap">
                  <table className="data">
                    <thead><tr><th>Name</th><th className="num">Reduction</th><th className="num">Max rank</th><th className="num">Order</th></tr></thead>
                    <tbody>
                      {data.strategies.map((strategy) => (
                        <tr key={strategy.name}>
                          <td className="mono tiny">{strategy.name}</td>
                          <td className="num">{(strategy.target_reduction * 100).toFixed(0)}%</td>
                          <td className="num">{strategy.max_rank}</td>
                          <td className="num">{strategy.order}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>

              <Panel title="Important limits">
                <div className="stack tiny muted" style={{ gap: 9 }}>
                  <p style={{ margin: 0 }}>No GPU was detected on this host; GPU paths are reported as blocked, never as verified.</p>
                  <p style={{ margin: 0 }}>GGUF/AWQ/GPTQ are not implemented. There is no fake exporter.</p>
                  <p style={{ margin: 0 }}>LoRA/EWC/OGD are bounded research mechanisms, not a claim of unlimited self-improvement.</p>
                </div>
              </Panel>
            </div>
          </div>
        )}
      </AsyncState>
    </>
  );
}

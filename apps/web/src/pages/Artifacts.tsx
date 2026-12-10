import { useState } from "react";
import { CheckCircle2, Download, FileJson, PackageOpen, ShieldCheck, XCircle } from "lucide-react";
import { api } from "../lib/api";
import { useAsync } from "../lib/hooks";
import type { ArtifactManifest } from "../lib/types";
import { downloadJson, formatBytes, formatDate, formatNumber, gateClass, shortHash } from "../lib/format";
import { ModelSelect } from "../components/ModelSelect";
import { Badge, EmptyState, ErrorBanner, KV, PageHeader, Panel } from "../components/ui";

export function ArtifactsPage() {
  const artifacts = useAsync<ArtifactManifest[]>(() => api.artifacts(), []);
  const [modelId, setModelId] = useState("");
  const [representation, setRepresentation] = useState("auto");
  const [int8, setInt8] = useState(false);
  const [selected, setSelected] = useState<ArtifactManifest | null>(null);
  const [verify, setVerify] = useState<Record<string, { valid: boolean; actual_hash?: string }>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const doExport = async () => {
    if (!modelId) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const response = await api.exportModel(modelId, representation, int8 ? "int8" : "none");
      setNotice(`Artifact ${response.artifact_id as string} written to the immutable store.`);
      artifacts.reload();
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(false);
    }
  };

  const doVerify = async (artifactId: string) => {
    setBusy(true);
    setError(null);
    try {
      const result = await api.verifyArtifact(artifactId);
      setVerify((current) => ({
        ...current,
        [artifactId]: { valid: Boolean(result.valid), actual_hash: result.actual_hash as string | undefined },
      }));
    } catch (err) {
      setError(err as Error);
      setVerify((current) => ({ ...current, [artifactId]: { valid: false } }));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader
        eyebrow="Lifecycle"
        title="Artifact Manager"
        lede="Immutable model artifacts with SHA-256 integrity, Pydantic-validated manifests and explicit representations (dense, MPO, INT8)."
        actions={<Badge tone="pass"><ShieldCheck size={11} /> hash verified</Badge>}
      />

      <div className="grid side">
        <div className="stack">
          <Panel title="Export an artifact" subtitle="Only validated or consolidated models can be exported.">
            <ModelSelect value={modelId} onChange={setModelId} onlyValidated />
            <div className="grid cols-2" style={{ marginTop: 14 }}>
              <div className="field">
                <label>Representation</label>
                <select aria-label="Artifact representation" className="select" value={representation} onChange={(event) => setRepresentation(event.target.value)}>
                  <option value="auto">Auto (dense / MPO as available)</option>
                  <option value="dense">Dense safetensors</option>
                  <option value="mpo">MPO cores + dense side weights</option>
                </select>
              </div>
              <div className="field" style={{ justifyContent: "flex-end" }}>
                <label className="check">
                  <input type="checkbox" checked={int8} onChange={(event) => setInt8(event.target.checked)} />
                  INT8 group-wise storage
                </label>
                <div className="hint">INT8 is artifact-level: int8 values + scales, dequantized on load.</div>
              </div>
            </div>
            <div className="row" style={{ marginTop: 16 }}>
              <button className="btn primary" onClick={doExport} disabled={!modelId || busy}>
                <PackageOpen size={14} /> {busy ? "Writing…" : "Export artifact"}
              </button>
            </div>
            {error && <div style={{ marginTop: 14 }}><ErrorBanner error={error} onRetry={doExport} /></div>}
            {notice && <div className="banner info" style={{ marginTop: 14 }}><CheckCircle2 size={15} /> {notice}</div>}
          </Panel>

          <Panel title="Artifacts" subtitle="Manifests found in the store and in registered model directories." flush>
            {artifacts.loading && !artifacts.data ? (
              <div style={{ padding: 20 }} className="skeleton skeleton-block" />
            ) : artifacts.error ? (
              <div style={{ padding: 20 }}><ErrorBanner error={artifacts.error} onRetry={artifacts.reload} /></div>
            ) : (artifacts.data ?? []).length === 0 ? (
              <div style={{ padding: 22 }}>
                <EmptyState
                  icon={<FileJson size={20} />}
                  title="No artifacts yet"
                  description="Validate a model, then export it to produce a manifest and hashed artifact."
                />
              </div>
            ) : (
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr>
                      <th>Artifact</th>
                      <th>Operation</th>
                      <th>Representation</th>
                      <th className="num">Bytes</th>
                      <th>Gate</th>
                      <th>Created</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {(artifacts.data ?? []).map((manifest) => (
                      <tr key={manifest.model_id} style={{ cursor: "pointer" }} onClick={() => setSelected(manifest)}>
                        <td>
                          <div className="mono tiny">{manifest.model_id}</div>
                          <div className="faint tiny">{shortHash(manifest.artifact_hash, 16)}</div>
                        </td>
                        <td className="muted">{manifest.operation}</td>
                        <td><Badge tone={manifest.representation === "mpo" ? "info" : manifest.representation === "quantized" ? "violet" : ""}>{manifest.representation}</Badge></td>
                        <td className="num">{formatBytes(manifest.bytes_after)}</td>
                        <td><Badge tone={gateClass(manifest.quality_gate)}>{manifest.quality_gate}</Badge></td>
                        <td className="muted tiny">{formatDate(manifest.created_at)}</td>
                        <td>
                          <div className="row" style={{ gap: 6 }}>
                            <button className="btn sm" disabled={busy} onClick={(event) => { event.stopPropagation(); doVerify(manifest.model_id); }}>
                              Verify
                            </button>
                            <button className="btn sm ghost" onClick={(event) => { event.stopPropagation(); downloadJson(`${manifest.model_id}.manifest.json`, manifest); }}>
                              <Download size={12} />
                            </button>
                          </div>
                          {verify[manifest.model_id] && (
                            <div style={{ marginTop: 5 }}>
                              {verify[manifest.model_id].valid ? (
                                <Badge tone="pass"><CheckCircle2 size={10} /> hash ok</Badge>
                              ) : (
                                <Badge tone="fail"><XCircle size={10} /> mismatch</Badge>
                              )}
                            </div>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </div>

        <div className="stack">
          {selected ? (
            <Panel title="Manifest" subtitle={selected.model_id}>
              <KV
                rows={[
                  ["Schema", selected.schema_version],
                  ["Operation", selected.operation],
                  ["Architecture", selected.architecture],
                  ["Source hash", <span className="mono tiny">{shortHash(selected.source_hash, 20)}</span>],
                  ["Artifact hash", <span className="mono tiny">{shortHash(selected.artifact_hash, 20)}</span>],
                  ["Params before", formatNumber(selected.parameters_before)],
                  ["Params after", formatNumber(selected.parameters_after)],
                  ["Bytes before", formatBytes(selected.bytes_before)],
                  ["Bytes after", formatBytes(selected.bytes_after)],
                  ["Ratio", selected.bytes_after ? `${(selected.bytes_before / selected.bytes_after).toFixed(2)}×` : "—"],
                  ["Seed", String(selected.seed)],
                  ["Gate", selected.quality_gate],
                ]}
              />
              <div className="sep" />
              <h3>Transformations</h3>
              <pre className="code">{JSON.stringify(selected.transformations, null, 2)}</pre>
              <h3 style={{ marginTop: 14 }}>Evaluation snapshot</h3>
              <pre className="code">{JSON.stringify(selected.evaluation, null, 2).slice(0, 4000)}</pre>
            </Panel>
          ) : (
            <Panel title="Integrity model">
              <div className="stack tiny muted" style={{ gap: 12 }}>
                <p style={{ margin: 0 }}>
                  Every artifact hash covers weight files in sorted order, including file names. Manifests are excluded
                  from their own hash to avoid a fixed-point.
                </p>
                <p style={{ margin: 0 }}>
                  Artifact IDs are immutable. Re-exporting the same model creates a new version instead of overwriting.
                </p>
                <p style={{ margin: 0 }}>
                  A mismatch is fatal: the loader refuses to load a corrupted artifact.
                </p>
              </div>
            </Panel>
          )}
        </div>
      </div>
    </>
  );
}

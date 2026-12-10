import { useState } from "react";
import { Link } from "react-router-dom";
import { Boxes, Copy, Database, FileCode2, Plus, RefreshCw, ShieldAlert, Trash2 } from "lucide-react";
import { api, ApiError } from "../lib/api";
import { useAsync } from "../lib/hooks";
import type { ModelInspection, ModelRecord } from "../lib/types";
import {
  formatBytes,
  formatDate,
  formatNumber,
  shortHash,
  stateClass,
} from "../lib/format";
import { AsyncState } from "../components/AsyncState";
import { Badge, EmptyState, ErrorBanner, Field, KV, PageHeader, Panel } from "../components/ui";

export function ModelsPage() {
  const models = useAsync<ModelRecord[]>(() => api.models(), []);
  const [selected, setSelected] = useState<string | null>(null);
  const [path, setPath] = useState("");
  const [name, setName] = useState("");
  const [noCopy, setNoCopy] = useState(false);
  const [busy, setBusy] = useState(false);
  const [formError, setFormError] = useState<Error | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);

  const inspection = useAsync<ModelInspection | null>(
    () => (selected ? api.inspect(selected) : Promise.resolve(null)),
    [selected],
  );

  const active = models.data?.find((model) => model.model_id === selected) ?? null;

  const doImport = async () => {
    setBusy(true);
    setFormError(null);
    setNotice(null);
    try {
      const record = await api.importModel(path, name || undefined, !noCopy);
      setNotice(`Imported ${record.name} (${record.model_id}).`);
      setPath("");
      setName("");
      models.reload();
      setSelected(record.model_id);
    } catch (error) {
      setFormError(error as Error);
    } finally {
      setBusy(false);
    }
  };

  const doDelete = async (modelId: string) => {
    setBusy(true);
    setFormError(null);
    try {
      await api.deleteModel(modelId);
      setConfirmDelete(null);
      setSelected(null);
      setNotice("Model deleted from the registry.");
      models.reload();
    } catch (error) {
      setFormError(error as Error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader
        eyebrow="Registry"
        title="Model Manager"
        lede="Import a local safetensors checkpoint, inspect its architecture and keep an immutable hash for every version."
        actions={
          <button className="btn" onClick={models.reload}>
            <RefreshCw size={14} /> Refresh
          </button>
        }
      />

      <div className="grid side">
        <div className="stack">
          <Panel title="Import checkpoint" subtitle="The source directory is copied; the original is never modified.">
            <div className="grid cols-2">
              <Field label="Local path" hint="Directory with config.json and .safetensors shards.">
                <input
                  className="input"
                  placeholder="/models/Llama-3.2-1B"
                  value={path}
                  onChange={(event) => setPath(event.target.value)}
                  spellCheck={false}
                />
              </Field>
              <Field label="Display name" hint="Optional; defaults to the directory name.">
                <input
                  className="input"
                  placeholder="llama-3.2-1b-base"
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  spellCheck={false}
                />
              </Field>
            </div>
            <div className="row" style={{ marginTop: 14, justifyContent: "space-between" }}>
              <label className="check">
                <input type="checkbox" checked={noCopy} onChange={(event) => setNoCopy(event.target.checked)} />
                Reference the source instead of copying it
              </label>
              <button className="btn primary" onClick={doImport} disabled={busy || path.trim().length === 0}>
                <Plus size={14} /> {busy ? "Working…" : "Import & inspect"}
              </button>
            </div>
            {formError && (
              <div style={{ marginTop: 14 }}>
                <ErrorBanner error={formError} onRetry={formError instanceof ApiError && formError.code === "API_OFFLINE" ? models.reload : undefined} />
              </div>
            )}
            {notice && (
              <div className="banner info" style={{ marginTop: 14 }}>
                <Boxes size={16} /> {notice}
              </div>
            )}
          </Panel>

          <Panel title="Registered models" subtitle="Newest first. State changes are audited." flush>
            <AsyncState state={models}>
              {(items) =>
                items.length === 0 ? (
                  <div style={{ padding: 22 }}>
                    <EmptyState
                      icon={<Database size={20} />}
                      title="No models registered"
                      description="Use the form above to import a safetensors checkpoint."
                    />
                  </div>
                ) : (
                  <div className="table-wrap">
                    <table className="data">
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th>Architecture</th>
                          <th>State</th>
                          <th className="num">Parameters</th>
                          <th className="num">Bytes</th>
                          <th>Created</th>
                          <th />
                        </tr>
                      </thead>
                      <tbody>
                        {items.map((model) => (
                          <tr key={model.model_id} style={{ cursor: "pointer" }} onClick={() => setSelected(model.model_id)}>
                            <td>
                              <div style={{ fontWeight: 560 }}>{model.name}</div>
                              <div className="mono faint tiny">
                                {model.model_id} · {shortHash(model.sha256, 10)}
                              </div>
                            </td>
                            <td className="muted">{model.architecture}</td>
                            <td>
                              <Badge tone={stateClass(model.state)}>{model.state}</Badge>
                            </td>
                            <td className="num">{formatNumber(model.parameters)}</td>
                            <td className="num">{formatBytes(model.artifact_bytes)}</td>
                            <td className="muted tiny">{formatDate(model.created_at)}</td>
                            <td>
                              <div className="row" style={{ gap: 6 }}>
                                <Link className="btn sm" to="/evaluation" onClick={(event) => event.stopPropagation()}>
                                  Evaluate
                                </Link>
                                {confirmDelete === model.model_id ? (
                                  <>
                                    <button className="btn sm danger" disabled={busy} onClick={(event) => { event.stopPropagation(); doDelete(model.model_id); }}>
                                      Confirm
                                    </button>
                                    <button className="btn sm ghost" onClick={(event) => { event.stopPropagation(); setConfirmDelete(null); }}>
                                      Cancel
                                    </button>
                                  </>
                                ) : (
                                  <button className="btn sm ghost" aria-label="Delete model" onClick={(event) => { event.stopPropagation(); setConfirmDelete(model.model_id); }}>
                                    <Trash2 size={13} />
                                  </button>
                                )}
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )
              }
            </AsyncState>
          </Panel>
        </div>

        <Panel
          title="Model inspector"
          subtitle={active ? active.name : "Select a model from the registry"}
          actions={active ? <Badge tone={stateClass(active.state)}>{active.state}</Badge> : null}
        >
          {!active ? (
            <EmptyState
              icon={<FileCode2 size={20} />}
              title="Nothing selected"
              description="Select a row to inspect configuration, hash, serialization and linear layer inventory."
            />
          ) : (
            <AsyncState state={inspection}>
              {(data) =>
                data ? (
                  <div className="stack">
                    <KV
                      rows={[
                        ["Model id", <span className="mono tiny">{data.sha256.slice(0, 24)}…</span>],
                        ["Architecture", data.architecture],
                        ["Parameters", formatNumber(data.parameters)],
                        ["Parameter bytes", formatBytes(data.parameter_bytes)],
                        ["Weight files", formatBytes(data.weight_bytes)],
                        ["Dtype", data.dtype],
                        ["Tokenizer", data.tokenizer],
                        ["Linear layers", formatNumber(data.linear_layers)],
                        ["Quantized", data.quantized ? <Badge tone="warn">yes</Badge> : "no"],
                      ]}
                    />
                    <div>
                      <h3 style={{ marginTop: 4 }}>Configuration</h3>
                      <pre className="code">{JSON.stringify(data.config, null, 2)}</pre>
                    </div>
                    {data.warnings.length > 0 && (
                      <div className="banner warn">
                        <ShieldAlert size={15} />
                        <div>{data.warnings.join(" ")}</div>
                      </div>
                    )}
                    <div>
                      <h3>Linear inventory</h3>
                      <div className="table-wrap" style={{ maxHeight: 280, overflow: "auto" }}>
                        <table className="data">
                          <thead>
                            <tr>
                              <th>Module</th>
                              <th className="num">Out</th>
                              <th className="num">In</th>
                              <th className="num">Params</th>
                            </tr>
                          </thead>
                          <tbody>
                            {data.linear_layers_detail.map((layer) => (
                              <tr key={layer.name}>
                                <td className="mono tiny">{layer.name}</td>
                                <td className="num">{layer.out_features}</td>
                                <td className="num">{layer.in_features}</td>
                                <td className="num">{formatNumber(layer.parameters)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                    <div className="row">
                      <button
                        className="btn sm"
                        onClick={() => navigator.clipboard?.writeText(active.model_id)}
                      >
                        <Copy size={12} /> Copy model id
                      </button>
                      <Link className="btn sm" to="/compression">
                        Compress
                      </Link>
                      <Link className="btn sm" to="/artifacts">
                        Export
                      </Link>
                    </div>
                  </div>
                ) : null
              }
            </AsyncState>
          )}
        </Panel>
      </div>
    </>
  );
}

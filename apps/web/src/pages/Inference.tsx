import { useState } from "react";
import { Radio, Send, Sparkles, SquareTerminal, Waves } from "lucide-react";
import { api, streamGeneration } from "../lib/api";
import type { GenerationResult, ModelRecord } from "../lib/types";
import { useAsync } from "../lib/hooks";
import { formatDate, formatNumber } from "../lib/format";
import { ModelSelect } from "../components/ModelSelect";
import { Badge, EmptyState, ErrorBanner, Field, PageHeader, Panel, Stat } from "../components/ui";

export function InferencePage() {
  const models = useAsync<ModelRecord[]>(() => api.models(), []);
  const [modelId, setModelId] = useState("");
  const [compareId, setCompareId] = useState("");
  const [prompt, setPrompt] = useState("Explain why measurement matters before optimisation.");
  const [maxTokens, setMaxTokens] = useState(48);
  const [temperature, setTemperature] = useState(0);
  const [streaming, setStreaming] = useState(true);
  const [output, setOutput] = useState("");
  const [result, setResult] = useState<GenerationResult | null>(null);
  const [compare, setCompare] = useState<GenerationResult | null>(null);
  const [busy, setBusy] = useState<"generate" | "compare" | null>(null);
  const [error, setError] = useState<Error | null>(null);

  const run = async () => {
    if (!modelId || !prompt.trim()) return;
    setBusy("generate");
    setError(null);
    setResult(null);
    setOutput("");
    try {
      if (streaming) {
        let text = "";
        let tokenCount = 0;
        let elapsed = 0;
        const started = performance.now();
        await streamGeneration(modelId, prompt, maxTokens, (delta, tokens, elapsedMs) => {
          text += delta;
          tokenCount = tokens;
          elapsed = elapsedMs;
          setOutput(text);
        });
        const wall = performance.now() - started;
        setResult({
          text,
          prompt,
          prompt_tokens: 0,
          generated_tokens: tokenCount,
          latency_ms: elapsed || wall,
          tokens_per_second: tokenCount / ((elapsed || wall) / 1000),
          stops: "stream",
          model_id: modelId,
        });
      } else {
        const response = await api.generate(modelId, prompt, maxTokens, temperature);
        setResult(response);
        setOutput(response.text);
      }
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  const runCompare = async () => {
    if (!modelId || !compareId || compareId === modelId) return;
    setBusy("compare");
    setError(null);
    try {
      const left = await api.generate(modelId, prompt, maxTokens, temperature);
      const right = await api.generate(compareId, prompt, maxTokens, temperature);
      setResult(left);
      setCompare(right);
      setOutput(left.text);
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(null);
    }
  };

  return (
    <>
      <PageHeader
        eyebrow="Runtime"
        title="Inference Lab"
        lede="Generate locally, stream tokens as they are produced and measure latency and tokens per second on this machine."
        actions={<Badge tone="info"><Radio size={11} /> local runtime</Badge>}
      />

      <div className="grid side">
        <div className="stack">
          <Panel title="Prompt" subtitle="The model and tokenizer are loaded from the immutable store.">
            <ModelSelect value={modelId} onChange={setModelId} />
            <div className="field" style={{ marginTop: 14 }}>
              <label>Prompt</label>
              <textarea
                className="textarea"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                maxLength={8000}
                spellCheck={false}
              />
            </div>
            <div className="grid cols-3" style={{ marginTop: 14 }}>
              <Field label="Max new tokens">
                <input className="input" type="number" min={1} max={1024} value={maxTokens} onChange={(event) => setMaxTokens(Number(event.target.value))} />
              </Field>
              <Field label="Temperature">
                <input className="input" type="number" step={0.1} min={0} max={3} value={temperature} onChange={(event) => setTemperature(Number(event.target.value))} />
              </Field>
              <Field label="Mode">
                <select aria-label="Generation mode" className="select" value={streaming ? "stream" : "batch"} onChange={(event) => setStreaming(event.target.value === "stream")}>
                  <option value="stream">Streaming</option>
                  <option value="batch">Batch</option>
                </select>
              </Field>
            </div>
            <div className="row" style={{ marginTop: 16 }}>
              <button className="btn primary" onClick={run} disabled={!modelId || !prompt.trim() || busy !== null}>
                <Send size={14} /> {busy === "generate" ? "Generating…" : "Generate"}
              </button>
              <button className="btn" onClick={runCompare} disabled={!modelId || !compareId || compareId === modelId || busy !== null}>
                <Sparkles size={14} /> Compare versions
              </button>
            </div>
            <div className="field" style={{ marginTop: 14 }}>
              <label>Comparison model</label>
              <select aria-label="Comparison model" className="select" value={compareId} onChange={(event) => setCompareId(event.target.value)}>
                <option value="">Select a second model…</option>
                {(models.data ?? []).filter((model) => model.model_id !== modelId).map((model) => (
                  <option key={model.model_id} value={model.model_id}>{model.name} · {model.state}</option>
                ))}
              </select>
            </div>
            {error && <div style={{ marginTop: 14 }}><ErrorBanner error={error} onRetry={run} /></div>}
          </Panel>

          <Panel
            title="Output"
            subtitle={streaming ? "Tokens are streamed over Server-Sent Events." : "Single batch generation."}
            actions={<Badge tone={busy === "generate" ? "warn" : ""}>{busy === "generate" ? "generating" : "idle"}</Badge>}
          >
            <div className="terminal">
              <span className="prompt">› </span>
              {output || (busy ? "…" : <span className="faint">The response will appear here.</span>)}
              {busy === "generate" && <span className="cursor" />}
            </div>
            {result && (
              <div className="grid cols-4" style={{ marginTop: 14 }}>
                <Stat label="Latency" value={`${result.latency_ms.toFixed(1)} ms`} />
                <Stat label="Tokens" value={formatNumber(result.generated_tokens)} />
                <Stat label="Tokens / s" value={result.tokens_per_second > 0 ? result.tokens_per_second.toFixed(1) : "—"} />
                <Stat label="Stop" value={result.stops} />
              </div>
            )}
          </Panel>

          {compare && result && (
            <Panel title="Version comparison" subtitle="Both outputs were produced on this host with the same prompt.">
              <div className="grid cols-2">
                {[result, compare].map((item) => (
                  <div key={item.model_id} className="panel" style={{ background: "rgba(7,10,9,0.35)" }}>
                    <div className="row" style={{ justifyContent: "space-between" }}>
                      <span className="mono tiny">{item.model_id}</span>
                      <Badge>{item.latency_ms.toFixed(1)} ms</Badge>
                    </div>
                    <pre className="code" style={{ marginTop: 10, minHeight: 120 }}>{item.text || "—"}</pre>
                  </div>
                ))}
              </div>
            </Panel>
          )}
        </div>

        <div className="stack">
          <Panel title="Runtime notes">
            <div className="stack tiny muted" style={{ gap: 12 }}>
              <div className="row"><SquareTerminal size={14} style={{ color: "var(--accent)" }} /> Generation is greedy at temperature 0.</div>
              <div className="row"><Waves size={14} style={{ color: "var(--accent)" }} /> Streaming yields one token at a time with elapsed time.</div>
              <div className="row"><Radio size={14} style={{ color: "var(--accent)" }} /> Latency is hardware-specific; no cross-machine claims.</div>
              <div className="row"><Sparkles size={14} style={{ color: "var(--accent)" }} /> Comparison loads both models sequentially on CPU.</div>
            </div>
          </Panel>
          <Panel title="Registered models" flush>
            {(models.data ?? []).length === 0 ? (
              <div style={{ padding: 20 }}>
                <EmptyState title="No models" description="Import a checkpoint to run inference." />
              </div>
            ) : (
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Name</th><th>State</th><th>Created</th></tr></thead>
                  <tbody>
                    {(models.data ?? []).map((model) => (
                      <tr key={model.model_id}>
                        <td>{model.name}<div className="mono faint tiny">{model.model_id}</div></td>
                        <td><Badge>{model.state}</Badge></td>
                        <td className="muted tiny">{formatDate(model.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </div>
      </div>
    </>
  );
}

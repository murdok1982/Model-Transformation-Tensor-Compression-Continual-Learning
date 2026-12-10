import { useEffect, useState } from "react";
import { Database, Plus } from "lucide-react";
import { api } from "../lib/api";
import type { ModelRecord } from "../lib/types";
import { useAsync } from "../lib/hooks";
import { formatNumber, stateClass } from "../lib/format";
import { Badge, EmptyState } from "./ui";
import { Link } from "react-router-dom";

export function ModelSelect({
  value,
  onChange,
  label = "Model",
  onlyValidated = false,
}: {
  value: string;
  onChange: (value: string) => void;
  label?: string;
  onlyValidated?: boolean;
}) {
  const models = useAsync<ModelRecord[]>(() => api.models(), []);
  const [items, setItems] = useState<ModelRecord[]>([]);

  useEffect(() => {
    if (!models.data) return;
    const filtered = onlyValidated
      ? models.data.filter((model) => model.validated || ["VALIDATED", "CONSOLIDATED", "EXPORTED"].includes(model.state))
      : models.data;
    setItems(filtered);
    if (!value && filtered.length > 0) onChange(filtered[0].model_id);
  }, [models.data, onlyValidated, value, onChange]);

  if (models.loading && models.data === null) {
    return <div className="skeleton" style={{ height: 36, borderRadius: 8 }} />;
  }

  if (models.error) {
    return (
      <div className="banner error">
        <span>Could not load models: {models.error.message}</span>
        <button className="btn sm" onClick={models.reload}>Retry</button>
      </div>
    );
  }

  if (items.length === 0) {
    return (
      <EmptyState
        icon={<Database size={20} />}
        title="No models registered"
        description="Import a local safetensors checkpoint to start a lifecycle."
        action={
          <Link className="btn primary" to="/models">
            <Plus size={14} /> Import model
          </Link>
        }
      />
    );
  }

  return (
    <div className="field">
      <label htmlFor="model-select">{label}</label>
      <select
        id="model-select"
        className="select"
        value={value}
        onChange={(event) => onChange(event.target.value)}
      >
        {items.map((model) => (
          <option key={model.model_id} value={model.model_id}>
            {model.name} · {formatNumber(model.parameters)} params · {model.state}
          </option>
        ))}
      </select>
      {value && (
        <div className="row tiny" style={{ marginTop: 4 }}>
          <span className="mono faint">{value}</span>
          {(() => {
            const current = items.find((model) => model.model_id === value);
            return current ? <Badge tone={stateClass(current.state)}>{current.state}</Badge> : null;
          })()}
        </div>
      )}
    </div>
  );
}

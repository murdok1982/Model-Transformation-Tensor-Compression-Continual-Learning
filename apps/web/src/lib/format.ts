import type { GateReport, ModelState } from "./types";

export function formatBytes(bytes: number | null | undefined, digits = 1): string {
  if (bytes === null || bytes === undefined) return "—";
  if (bytes === 0) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  const index = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const value = bytes / Math.pow(1024, index);
  return `${value.toFixed(index === 0 ? 0 : digits)} ${units[index]}`;
}

export function formatNumber(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toLocaleString("en-US", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function relativeTime(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  const seconds = Math.floor((Date.now() - date.getTime()) / 1000);
  if (seconds < 60) return `${seconds}s ago`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
  return `${Math.floor(seconds / 86400)}d ago`;
}

export function formatMetric(value: number | null, unit?: string, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  if (unit === "ratio") return formatPercent(value);
  if (unit === "ms") return `${value.toFixed(2)} ms`;
  if (unit === "perplexity") return value.toFixed(3);
  if (Math.abs(value) >= 1000) return formatNumber(value, 1);
  return Number(value.toFixed(digits)).toString();
}

export function gateClass(status: string | null | undefined): string {
  if (status === "PASS") return "pass";
  if (status === "FAIL") return "fail";
  return "inconclusive";
}

export function gateColor(status: string | null | undefined): string {
  if (status === "PASS") return "var(--success)";
  if (status === "FAIL") return "var(--danger)";
  return "var(--warning)";
}

export function stateClass(state: ModelState | string): string {
  switch (state) {
    case "VALIDATED":
    case "CONSOLIDATED":
    case "EXPORTED":
      return "pass";
    case "REJECTED":
    case "ROLLED_BACK":
      return "red";
    case "COMPRESSED":
    case "RECOVERED":
      return "info";
    case "ABLITERATED":
    case "LEARNING_CANDIDATE":
      return "violet";
    case "BASELINE_VALIDATED":
      return "green";
    default:
      return "";
  }
}

export function gateSummary(gate: GateReport | null | undefined): string {
  if (!gate) return "No gate evaluation";
  const blocking = gate.checks.filter((check) => check.status !== "PASS");
  if (gate.status === "PASS") return "All checks passed";
  return blocking.map((check) => `${check.name}: ${check.status}`).join(" · ");
}

export function shortHash(hash: string | null | undefined, length = 12): string {
  if (!hash) return "—";
  return hash.slice(0, length);
}

export function downloadJson(filename: string, payload: unknown): void {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

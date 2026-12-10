import type { ReactNode } from "react";
import { Fragment } from "react";
import { AlertTriangle, Inbox, RefreshCw } from "lucide-react";
import type { GateReport } from "../lib/types";
import { formatMetric, gateClass, gateSummary } from "../lib/format";
import { Link } from "react-router-dom";

export function Panel({
  title,
  subtitle,
  actions,
  children,
  className = "",
  flush = false,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  flush?: boolean;
}) {
  return (
    <section className={`panel ${flush ? "flush" : ""} ${className}`}>
      {(title || subtitle || actions) && (
        <div className="panel-head" style={flush ? { padding: "18px 20px 0", marginBottom: 12 } : undefined}>
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p className="panel-sub">{subtitle}</p>}
          </div>
          {actions && <div className="row">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function PageHeader({
  eyebrow,
  title,
  lede,
  actions,
}: {
  eyebrow: string;
  title: string;
  lede?: string;
  actions?: ReactNode;
}) {
  return (
    <header className="page-head">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        {lede && <p className="lede">{lede}</p>}
      </div>
      {actions && <div className="row">{actions}</div>}
    </header>
  );
}

export function Stat({
  label,
  value,
  suffix,
  foot,
}: {
  label: string;
  value: ReactNode;
  suffix?: ReactNode;
  foot?: ReactNode;
}) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">
        {value}
        {suffix && <small>{suffix}</small>}
      </div>
      {foot && <div className="stat-foot">{foot}</div>}
    </div>
  );
}

export function Badge({ children, tone = "" }: { children: ReactNode; tone?: string }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

export function Meter({ value, tone = "" }: { value: number; tone?: string }) {
  const clamped = Math.max(0, Math.min(1, value));
  return (
    <div className={`meter ${tone}`} role="progressbar" aria-valuenow={Math.round(clamped * 100)} aria-valuemin={0} aria-valuemax={100}>
      <span style={{ width: `${clamped * 100}%` }} />
    </div>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="field">
      <label>{label}</label>
      {children}
      {hint && <div className="hint">{hint}</div>}
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: ReactNode;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty-icon">{icon ?? <Inbox size={20} />}</div>
      <h3>{title}</h3>
      <p>{description}</p>
      {action}
    </div>
  );
}

export function ErrorBanner({ error, onRetry }: { error: Error; onRetry?: () => void }) {
  const hint = "hint" in error ? (error as Error & { hint?: string }).hint : undefined;
  return (
    <div className="banner error" role="alert">
      <AlertTriangle size={16} />
      <div>
        <strong>{error.message}</strong>
        {hint && <div className="tiny" style={{ marginTop: 2, opacity: 0.8 }}>{hint}</div>}
      </div>
      {onRetry && (
        <button className="btn sm" onClick={onRetry}>
          <RefreshCw size={12} /> Retry
        </button>
      )}
    </div>
  );
}

export function SkeletonPage() {
  return (
    <div className="stack">
      <div className="skeleton skeleton-line" style={{ width: "32%", height: 26 }} />
      <div className="grid cols-4">
        {[0, 1, 2, 3].map((index) => (
          <div className="skeleton skeleton-block" key={index} />
        ))}
      </div>
      <div className="skeleton skeleton-block" style={{ height: 220 }} />
      <div className="skeleton skeleton-block" style={{ height: 160 }} />
    </div>
  );
}

export function InlineNotice({ tone = "info", children }: { tone?: "info" | "warn"; children: ReactNode }) {
  return <div className={`banner ${tone}`}>{children}</div>;
}

export function GatePanel({ gate }: { gate: GateReport | null | undefined }) {
  if (!gate) {
    return (
      <div className="gate inconclusive">
        <div className="gate-title">
          <Badge tone="warn">INCONCLUSIVE</Badge>
          <strong>No quality gate was evaluated</strong>
        </div>
        <p className="muted tiny" style={{ margin: 0 }}>
          A candidate cannot be promoted without a gate report. Run an evaluation against a reference model.
        </p>
      </div>
    );
  }
  return (
    <div className={`gate ${gateClass(gate.status)}`}>
      <div className="gate-title">
        <Badge tone={gateClass(gate.status)}>{gate.status}</Badge>
        <strong>Quality gate</strong>
        <span className="faint tiny" style={{ marginLeft: "auto" }}>{gateSummary(gate)}</span>
      </div>
      <div className="table-wrap">
        <table className="data">
          <thead>
            <tr>
              <th>Check</th>
              <th>Status</th>
              <th className="num">Observed</th>
              <th className="num">Threshold</th>
              <th>Message</th>
            </tr>
          </thead>
          <tbody>
            {gate.checks.map((check) => (
              <tr key={check.name}>
                <td className="mono">{check.name}</td>
                <td>
                  <Badge tone={gateClass(check.status)}>{check.status}</Badge>
                </td>
                <td className="num">{formatMetric(check.observed)}</td>
                <td className="num">{formatMetric(check.threshold)}</td>
                <td className="muted">{check.message}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {gate.notes.length > 0 && (
        <ul className="tiny muted" style={{ margin: "12px 0 0", paddingLeft: 18 }}>
          {gate.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function ImportLink() {
  return (
    <Link className="btn primary" to="/models">
      Import a model
    </Link>
  );
}

export function KV({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="kv">
      {rows.map(([key, value]) => (
        <Fragment key={key}>
          <dt>{key}</dt>
          <dd>{value}</dd>
        </Fragment>
      ))}
    </dl>
  );
}

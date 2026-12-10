import { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  Blocks,
  Boxes,
  BrainCircuit,
  Gauge,
  LayoutDashboard,
  Menu,
  PackageOpen,
  Settings2,
  TerminalSquare,
  Wand2,
  Workflow,
  X,
} from "lucide-react";
import { useAsync } from "../lib/hooks";
import { api } from "../lib/api";

const NAV = [
  {
    label: "Operations",
    items: [
      { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
      { to: "/models", label: "Model Manager", icon: Boxes },
      { to: "/pipeline", label: "Pipeline", icon: Workflow },
    ],
  },
  {
    label: "Transformation",
    items: [
      { to: "/ablation", label: "Abliteration Studio", icon: Wand2 },
      { to: "/compression", label: "Compression Studio", icon: Blocks },
      { to: "/continual", label: "Continual Learning", icon: BrainCircuit },
    ],
  },
  {
    label: "Inspect",
    items: [
      { to: "/evaluation", label: "Evaluation Center", icon: Gauge },
      { to: "/inference", label: "Inference Lab", icon: TerminalSquare },
      { to: "/artifacts", label: "Artifact Manager", icon: PackageOpen },
    ],
  },
  {
    label: "System",
    items: [{ to: "/settings", label: "Settings", icon: Settings2 }],
  },
];

const TITLES: Record<string, [string, string]> = {
  "/": ["Overview", "Dashboard"],
  "/models": ["Registry", "Model Manager"],
  "/pipeline": ["Automation", "Pipeline"],
  "/ablation": ["Transformation", "Abliteration Studio"],
  "/compression": ["Transformation", "Compression Studio"],
  "/continual": ["Research", "Continual Learning Lab"],
  "/evaluation": ["Verification", "Evaluation Center"],
  "/inference": ["Runtime", "Inference Lab"],
  "/artifacts": ["Lifecycle", "Artifact Manager"],
  "/settings": ["System", "Settings"],
};

export function Layout() {
  const location = useLocation();
  const [open, setOpen] = useState(false);
  const health = useAsync(() => api.health(), []);
  const [section, title] = TITLES[location.pathname] ?? ["MURDOK MODEL FORGE", "Workspace"];

  return (
    <div className="shell">
      <aside className={`sidebar ${open ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-mark">
            <div className="brand-hex" />
            <div>
              <div className="brand-name">MURDOK</div>
              <div className="brand-sub">Model Forge</div>
            </div>
            <button
              className="btn ghost nav-toggle"
              aria-label="Close navigation"
              onClick={() => setOpen(false)}
              style={{ marginLeft: "auto" }}
            >
              <X size={16} />
            </button>
          </div>
        </div>
        <nav className="nav" aria-label="Primary">
          {NAV.map((group) => (
            <div className="nav-group" key={group.label}>
              <div className="nav-label">{group.label}</div>
              {group.items.map((item) => (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}
                  onClick={() => setOpen(false)}
                >
                  <item.icon />
                  <span>{item.label}</span>
                </NavLink>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="row">
            <span className={`dot ${health.error ? "offline" : ""}`} />
            <span>{health.error ? "API offline" : "Local API connected"}</span>
          </div>
          <div style={{ marginTop: 6 }}>v0.1.0 · local-first · no telemetry</div>
        </div>
      </aside>

      <div className="main">
        <div className="mobile-bar">
          <button className="btn ghost nav-toggle" aria-label="Open navigation" onClick={() => setOpen(true)}>
            <Menu size={18} />
          </button>
          <strong style={{ fontSize: 12, letterSpacing: "0.12em" }}>MURDOK MODEL FORGE</strong>
          <span className={`dot ${health.error ? "offline" : ""}`} />
        </div>

        <header className="topbar">
          <div className="crumbs">
            <span>{section}</span>
            <span>/</span>
            <strong>{title}</strong>
          </div>
          <div className="top-actions">
            <span className="badge">
              <Activity size={11} /> {health.data ? "online" : health.error ? "offline" : "checking"}
            </span>
            <span className="badge info">CPU-first</span>
          </div>
        </header>

        <main className="content">
          <Outlet />
        </main>
      </div>
    </div>
  );
}

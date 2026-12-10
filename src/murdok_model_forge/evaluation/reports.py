"""Human-readable evaluation reports (Markdown and self-contained HTML)."""

from __future__ import annotations

import html
import json
from pathlib import Path

from ..core.contracts import EvaluationReport, GateStatus
from ..core.paths import atomic_write_text


def _status_color(status: GateStatus) -> str:
    return {GateStatus.PASS: "#3ddc91", GateStatus.FAIL: "#f0605c"}.get(status, "#e8b44a")


def render_markdown(report: EvaluationReport) -> str:
    lines = [
        f"# Evaluation report — {report.model_id}",
        "",
        f"- **Suite:** {report.suite}",
        f"- **Samples:** {report.samples}",
        f"- **Seed:** {report.seed}",
        f"- **Created:** {report.created_at.isoformat()}",
        "",
        "## Metrics",
        "",
        "| Metric | Value | Status | Samples | Note |",
        "| :--- | ---: | :--- | ---: | :--- |",
    ]
    for name, metric in sorted(report.metrics.items()):
        value = "—" if metric.value is None else f"{metric.value:.6g}"
        lines.append(
            f"| `{name}` | {value} | {metric.status.value} | {metric.samples or '—'} | "
            f"{metric.note or ''} |"
        )
    if report.gate is not None:
        lines.extend(
            [
                "",
                f"## Quality gate: **{report.gate.status.value}**",
                "",
                "| Check | Status | Observed | Threshold | Message |",
                "| :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        for check in report.gate.checks:
            observed = "—" if check.observed is None else f"{check.observed:.6g}"
            threshold = "—" if check.threshold is None else f"{check.threshold:.6g}"
            lines.append(
                f"| `{check.name}` | {check.status.value} | {observed} | {threshold} | "
                f"{check.message} |"
            )
    if report.notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {note}" for note in report.notes)
    return "\n".join(lines) + "\n"


def render_html(report: EvaluationReport) -> str:
    rows = []
    for name, metric in sorted(report.metrics.items()):
        value = "—" if metric.value is None else f"{metric.value:.6g}"
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(name)}</code></td>"
            f"<td class='num'>{html.escape(value)}</td>"
            f"<td>{html.escape(metric.status.value)}</td>"
            f"<td class='num'>{html.escape(str(metric.samples or '—'))}</td>"
            f"<td>{html.escape(metric.note or '')}</td>"
            "</tr>"
        )
    gate_block = ""
    if report.gate is not None:
        checks = []
        for check in report.gate.checks:
            observed = "—" if check.observed is None else f"{check.observed:.6g}"
            threshold = "—" if check.threshold is None else f"{check.threshold:.6g}"
            checks.append(
                "<tr>"
                f"<td><code>{html.escape(check.name)}</code></td>"
                f"<td style='color:{_status_color(check.status)}'>{check.status.value}</td>"
                f"<td class='num'>{observed}</td>"
                f"<td class='num'>{threshold}</td>"
                f"<td>{html.escape(check.message)}</td>"
                "</tr>"
            )
        gate_block = f"""
        <section>
          <h2>Quality gate:
            <span style="color:{_status_color(report.gate.status)}">{report.gate.status.value}</span>
          </h2>
          <table><thead><tr><th>Check</th><th>Status</th><th>Observed</th>
          <th>Threshold</th><th>Message</th></tr></thead><tbody>{''.join(checks)}</tbody></table>
        </section>"""

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MURDOK MODEL FORGE — Evaluation {html.escape(report.model_id)}</title>
<style>
:root{{--bg:#0b0f0e;--surface:#131917;--border:#26302c;--text:#e8ede9;--muted:#8fa39a;--accent:#3ddc91}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);
font:14px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:40px}}
main{{max-width:1020px;margin:0 auto}}h1,h2{{font-weight:600;letter-spacing:-.02em}}
h1{{font-size:24px;margin:0 0 6px}}h2{{font-size:17px;margin:32px 0 12px}}
.sub{{color:var(--muted);margin-bottom:28px}}
section{{background:var(--surface);border:1px solid var(--border);border-radius:12px;
padding:20px;margin:18px 0}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{text-align:left;padding:8px 10px;
border-bottom:1px solid var(--border)}}th{{color:var(--muted);font-weight:500}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}code{{font-family:ui-monospace,monospace;
color:var(--accent);font-size:12px}}.foot{{color:var(--muted);font-size:12px;margin-top:30px}}
</style></head><body><main>
<h1>MURDOK MODEL FORGE</h1>
<div class="sub">Evaluation report · {html.escape(report.model_id)} · {html.escape(report.suite)}</div>
<section><h2>Metrics</h2><table><thead><tr><th>Metric</th><th>Value</th>
<th>Status</th><th>Samples</th><th>Note</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>
{gate_block}
<div class="foot">Generated {html.escape(report.created_at.isoformat())} · seed {report.seed} ·
Measured values only; no estimates are presented as measurements.</div>
</main></body></html>"""


def write_reports(report: EvaluationReport, directory: Path, *, stem: str | None = None) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    name = stem or f"{report.model_id}-{report.id}"
    json_path = directory / f"{name}.json"
    md_path = directory / f"{name}.md"
    html_path = directory / f"{name}.html"
    atomic_write_text(json_path, json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    atomic_write_text(md_path, render_markdown(report))
    atomic_write_text(html_path, render_html(report))
    return {"json": json_path, "markdown": md_path, "html": html_path}


__all__ = ["render_html", "render_markdown", "write_reports"]

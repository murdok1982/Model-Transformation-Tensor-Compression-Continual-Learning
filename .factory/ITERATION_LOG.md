# ITERATION LOG

Registro cronológico de ejecución real. Cada entrada enlaza un comando con su resultado; no se rellenan resultados no ejecutados.

---

## 2026-12-10 · Fase 0 — Auditoría

- Inspección de los dos repositorios fuente y del PDF científico.
- `TensorCompact-Engine`: **289 passed** (139 s) en el entorno compartido.
- `Abliteration`: **188 passed, 1 failed** (`accelerate` ausente para `device_map`); fallo ambiental, no de lógica.
- Se identificó el segundo PDF gráfico (`Cómo_aprende_una_máquina_sin_crecer_ni_olvidar.pdf`) y el audio (`IA_que_se_automejora_sin_crecer.m4a`).

## 2026-12-10 · Fase 1 — Contratos y núcleo

- Scaffold del monorepo, `pyproject.toml`, contratos Pydantic, errores tipados, hashing, paths y auditoría.
- SQLite registry con máquina de estados.
- Entorno Python 3.12 en `/tmp/opencode/forge-venv` por limitación de symlinks de exFAT.

## 2026-12-10 · Fase 2 — Modelos

- Loader safetensors-only, inspección, descubrimiento de proyecciones residuales, MoE y pesos atados.
- Tiny Llama real + tokenizer BPE byte-level para tests offline.

## 2026-12-10 · Fase 3 — Abliteration

- Captura con hooks, direcciones por diferencia de medias, AUC held-out, ortogonalización multi-dirección, perfiles y pipeline con gate.
- Test de fuga de prompts: los informes solo guardan digest.

## 2026-12-10 · Fase 4 — Compresión

- TT-SVD, MPO, shape search, sensibilidad, rank planner, surgeon, cuantización, pipeline.
- Verificación de la identidad `‖W−Ŵ‖² = Σ εₖ²`.
- La compresión de pesos aleatorios del demo es rechazada por el gate (error 74 %), como debe ser.

## 2026-12-10 · Fase 5 — Evaluación

- Perplejidad contra referencia independiente, KL, capacidades deterministas, seguridad heurística, latencia y gate tri-estado.

## 2026-12-10 · Fase 6 — Continual Learning

- Memoria episódica acotada, anclas inmutables, verificador AST/tests, LoRA, Fisher/EWC, OGD, wake/sleep, consolidación y rollback.
- Demo: wake con 4 experiencias verificadas; sleep con 4 steps; gate PASS; consolidación; rollback con hash idéntico.

## 2026-12-10 · Fase 7 — API, CLI y UI

- FastAPI, jobs, SSE, 10 vistas React, design system, estados loading/empty/error.
- `npm run build`: OK; bundle dividido (react/charts).
- Lighthouse: **1.00 / 1.00 / 1.00**.
- Auditoría responsive con iframes: 375/768/1440 sin overflow.

## 2026-12-10 · Fase 8 — Hardening

- Ruff: **All checks passed**.
- MyPy: **Success: no issues found in 85 source files**.
- Pytest: **130 passed**.
- `pip-audit`: **No known vulnerabilities found** (torch local omitido).
- Contratos: **CONTRACTS VALID** (68 AC, 67 anchors).
- `check_forbidden_apis`: **OK**.

## 2026-12-10 · Entrega editorial

- README académico con diagramas Mermaid, mapa mental, fórmulas y límites.
- Cómic de 12 páginas desplegado inline en el README.
- Audioestudio con reproductor HTML interactivo (waveform, seek, velocidad, teclado).

---

## Comandos de reproducción

```bash
pytest -q
ruff check src tests examples
mypy src/murdok_model_forge
python scripts/validate_contracts.py
python scripts/check_forbidden_apis.py
python scripts/export_schemas.py
cd apps/web && npm run build
```

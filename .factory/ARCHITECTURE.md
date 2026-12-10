# ARCHITECTURE — MURDOK MODEL FORGE

- **Version:** 1.0
- **Stack:** Python 3.12 / PyTorch / Transformers / Safetensors / Pydantic v2 / FastAPI / SQLite / React 19 / TypeScript / Vite
- **Deployment:** local-first, single process family (API + static UI), CPU by default, CUDA optional
- **Status:** implemented

---

## 1. SYSTEM CONTEXT

```mermaid
flowchart LR
  U[Operator] -->|React UI :5173| API[FastAPI :8000]
  U -->|forge CLI| CLI[Typer CLI]
  API --> SVC[Application services]
  CLI --> SVC
  SVC --> REG[(SQLite registry)]
  SVC --> FS[(Artifact store / safetensors)]
  SVC --> HF[Transformers models]
  SVC --> MATH[Numerical engines]
  SVC --> CL[CS-CLM loop]
  CL --> VER[External verifiers]
  MATH --> TORCH[PyTorch CPU/CUDA]
```

One lifecycle, one registry, one artifact contract. The UI and CLI are alternate clients of the same services.

## 2. MODULE TOPOLOGY

```text
src/murdok_model_forge/
├── core/           config, errors, hashing, contracts, redaction, events, audit
├── secure/         path validation, manifest validation, token auth
├── hardware/       detection + memory planner
├── models/         loader, inspection, adapter discovery, registry
├── ablation/       capture, direction, orthogonalise, profiles, pipeline
├── compression/    tensorize, tt_svd, mpo layer, shape search, sensitivity,
│                   rank planning, surgeon, quantisation
├── recovery/       distillation / calibration
├── evaluation/     metrics, capabilities, safety, gate, reports
├── continual/      episodic, anchors, verifier, lora, fisher, ewc, ogd,
│                   wake, sleep, consolidation
├── artifacts/      manifests, store, export, integrity
├── inference/      engines, generation, streaming
├── api/            FastAPI app, schemas, routes
└── cli.py          Typer entry point
```

Dependency rule: `api → services → (models|ablation|compression|evaluation|continual|artifacts|inference) → core`. Nothing in `core` imports a feature module. Numerical modules never import the API.

## 3. DATA MODEL

### 3.1 SQLite registry (single file `.db` inside storage root)

```sql
models(
  model_id TEXT PRIMARY KEY, name TEXT, architecture TEXT, source TEXT,
  parent_model_id TEXT, version INTEGER, tokenizer TEXT, dtype TEXT,
  parameters INTEGER, artifact_bytes INTEGER, sha256 TEXT UNIQUE,
  license TEXT, state TEXT, config_json TEXT, metrics_json TEXT,
  hardware_json TEXT, created_at TEXT, validated INTEGER
);
transformations(
  id TEXT PRIMARY KEY, model_id TEXT, parent_model_id TEXT, operation TEXT,
  config_json TEXT, result_json TEXT, created_at TEXT
);
evaluations(
  id TEXT PRIMARY KEY, model_id TEXT, suite TEXT, report_json TEXT, created_at TEXT
);
checkpoints(
  id TEXT PRIMARY KEY, model_id TEXT, path TEXT, sha256 TEXT, kind TEXT,
  parent_checkpoint TEXT, created_at TEXT, metadata_json TEXT
);
episodes(
  id TEXT PRIMARY KEY, episode_hash TEXT UNIQUE, task_json TEXT,
  candidates_json TEXT, rewards_json TEXT, domain TEXT, source TEXT,
  success_rate REAL, created_at TEXT, verified INTEGER
);
audit(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, action TEXT,
      subject TEXT, outcome TEXT, detail_redacted TEXT);
```

WAL mode, foreign keys, transactional writes. Registry and episodic memory share the DB file but are separate tables/repositories.

### 3.2 Model states

```text
IMPORTED → INSPECTED → BASELINE_VALIDATED → ABLITERATED → COMPRESSED
        → RECOVERED → LEARNING_CANDIDATE → CONSOLIDATED → VALIDATED
        → EXPORTED
any → REJECTED | ROLLED_BACK
```

Transitions are whitelisted. `ABLITERATED`/`COMPRESSED` never imply `VALIDATED`.

### 3.3 Manifest (Pydantic, JSON Schema exported)

Required fields: `schema_version, model_id, parent_model_id, operation, architecture, source_hash, artifact_hash, parameters_before/after, bytes_before/after, transformations[], evaluation{}, hardware{}, dependencies{}, seed, created_at, quality_gate`. Validation rejects unknown versions and missing hashes.

## 4. NUMERICAL CORE

### 4.1 Tensorisation

`(M,N) → (m₁,n₁,…,m_d,n_d)` with the interleaved permutation. Padding is zero-fill; crop restores logical shape. The convention is normative and tested by round-trip.

### 4.2 TT-SVD

Sequential SVD with left-orthonormal sweep:

```
W ≈ Σ_{r₁…r_{d-1}} G₁[1,m₁,n₁,r₁] ⋯ G_d[r_{d-1},m_d,n_d,1]
```

Rank policies: `fixed`, `energy` (retained spectral energy), `tolerance` (discarded mass), `budget` (parameter cap). Error identity:

```
‖W − Ŵ‖²_F = Σ_k ε_k²
```

Every decomposition records per-bond εₖ, retained energy, ranks, params, elapsed time and estimated peak bytes.

### 4.3 MPO layer

`MPOLinear` contracts cores directly with `einsum`, never materialising the dense weight in `forward`. Input padding and dtype are validated. `reconstruct_weight()` is test/export-only.

### 4.4 Sensitivity and rank planning

- Proxy sensitivity: `‖W‖_F` combined with activation RMS and output-channel variance; normalised across layers.
- Planner: given per-layer sensitivity, dense parameter counts and a global budget, solve a greedy allocation of uniform per-layer ranks (search ranks per layer, allocate to the highest marginal error reduction per parameter). Deterministic and auditable.
- Never applies one global rank by default.

### 4.5 Ablation

Direction estimation: difference of class means per layer, ROC-AUC on held-out prompts, selection by `(AUC, separation)`. Orthogonalisation supports a direction matrix `R`:

```
W ← W − scale · R Rᵀ W          (R orthonormal, columns = directions)
```

Residual projection `RᵀW_new = (1−scale)RᵀW` is asserted. Fused MoE tensors `[E,H,I]` supported. Input tensor is never mutated; the pipeline writes into a cloned candidate.

### 4.6 Continual learning

- **LoRA** (`r ≪ d`): `W_eff = W + (α/r)BA`. Adapter is ephemeral; merge computes `ΔW` then resets `A,B` to zero.
- **Fisher diagonal:** empirical `E[(∂ log p/∂θ)²]`, EMA with decay; stored as safetensors.
- **EWC penalty:** `(λ/2) Σ F_i (θ_i − θ*_i)²` on the adapter parameters (base frozen).
- **OGD projection:** for each target layer, compute top-k right singular vectors `U` of anchor input activations; project `ΔW ← ΔW(I − UUᵀ)`. Fixed budget k per layer.
- **Safe merge:** trim low-magnitude entries by quantile, damp by `1/(1+γF)`, OGD-project, then add to a candidate copy. Atomic promotion after gate.
- **Wake:** curriculum tasks, G candidates, external verifier, success-rate frontier filter, episodic insertion.
- **Sleep:** adapter training on verified experiences + anchor replay + KL to base + EWC; merge; regression gate; promote or discard; adapter reset.

## 5. STARTUP & LIFECYCLE

```mermaid
sequenceDiagram
  participant UI
  participant API
  participant Registry
  participant Store
  UI->>API: POST /api/models/import {path}
  API->>Store: validate path, hash weights
  API->>Registry: insert model (IMPORTED)
  API->>Registry: transition INSPECTED
  API-->>UI: ModelRecord
  UI->>API: POST /api/ablation/analyze
  API->>Store: load base (read-only)
  API->>API: capture → directions → plan
  API-->>UI: analysis report
  UI->>API: POST /api/ablation/run
  API->>Store: checkpoint base
  API->>API: clone → transform → evaluate → gate
  alt PASS
    API->>Registry: candidate ABLITERATED
  else FAIL
    API->>Registry: candidate REJECTED
  end
```

Long operations run in a bounded `ThreadPoolExecutor` with a job registry (`GET /api/jobs/{id}`), progress events and cancellation flags. At most one GPU-heavy job at a time (semaphore).

## 6. HARDWARE PLANNER

- Detect CPU model/cores, RAM total/available, CUDA availability/VRAM, dtype support.
- Modes: `CPU_ONLY`, `GPU`, `AUTO`, `LOW_MEMORY`.
- Estimate decomposition peak: `max_k(prefix_k · r_k · element_size)` plus input copy; merge peak: model state + delta + optimizer state for adapters.
- Refuse a job whose projected peak exceeds the budget; never fall back silently from CUDA to CPU on a CUDA error.

## 7. SECURITY ARCHITECTURE

- Bind `127.0.0.1` by default. Optional bearer token.
- CORS allowlist: `http://localhost:5173`, `http://127.0.0.1:5173`.
- Security headers: CSP (self + inline styles for Vite build), `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`.
- All paths resolved under the storage root with `Path.resolve()` + `is_relative_to`; traversal rejected.
- No pickle; safetensors/JSON/YAML-safe only. `yaml.safe_load`.
- Model code execution disabled (`trust_remote_code=False` enforced).
- Verifier sandbox: AST arithmetic evaluator by default; subprocess runner explicitly enabled with timeout, isolated temp cwd, sanitized env and no network guarantees documented honestly.
- Audit log with redaction; error responses carry stable codes, never stack traces.
- Destructive actions require `confirm=true`; checkpoints are immutable.

## 8. UI DESIGN SYSTEM

- Layout: fixed sidebar (260 px) + content; collapses to top bar under 900 px.
- Tokens as CSS custom properties (`--bg`, `--surface`, `--accent`, …), no ad-hoc colors.
- Components: `Panel`, `Stat`, `Badge`, `Button`, `Field`, `AsyncState` (loading/empty/error), `Meter`, `DataTable`, `LogStream`, `StageRail`.
- Charts: Recharts (area/bar) with accessible fallbacks (values also rendered as text).
- Motion: 120–200 ms opacity/transform only; respects `prefers-reduced-motion`.
- States: every data view routes through `AsyncState`.

## 9. DECISION SUMMARY

| ID | Decision | Rationale |
| :--- | :--- | :--- |
| ADR-001 | Reimplement algorithms instead of vendoring packages | incompatible contracts; need one lifecycle and one set of errors |
| ADR-002 | SQLite registry, JSON/Safetensors artifacts | local-first, transactional, no server |
| ADR-003 | Pydantic manifests + JSON Schema | machine-verifiable artifacts |
| ADR-004 | MPO as in-memory representation, HF dense for universal export | HF cannot serialize custom modules; export keeps compatibility |
| ADR-005 | LoRA implemented in-house | avoid PEFT dependency drift; full control of merge math and tests |
| ADR-006 | Gate returns INCONCLUSIVE distinct from PASS | prevents silent approval with insufficient evidence |
| ADR-007 | Anchor memory immutable and never model-generated | model-collapse mitigation from the paper |
| ADR-008 | No GGUF promise | no validated exporter; honesty over checkbox features |
| ADR-009 | Thread jobs + polling, not a distributed queue | single local user; no Kafka/K8s justified |
| ADR-010 | Frontend static build served by API in production | one entry point, no separate server needed |

## 10. EXTENSION POINTS

- New decomposer: implement `fit(weight, **policy) -> DecompositionResult` and register in `compression/registry.py`.
- New verifier: implement `Verifier.verify(task, candidate) -> Verification` and register by domain.
- New evaluation suite: implement `Suite.run(model, tokenizer) -> SuiteResult`.
- New inference backend: implement `Engine.generate(...)`.
- New artifact format: implement `ArtifactCodec` with explicit capabilities; unsupported formats must return `NOT_AVAILABLE`.

## 11. DEPENDENCY GRAPH

```mermaid
flowchart TD
  core --> secure
  core --> hardware
  core --> models
  models --> ablation
  models --> compression
  compression --> recovery
  models --> evaluation
  ablation --> evaluation
  compression --> evaluation
  evaluation --> continual
  models --> continual
  continual --> artifacts
  evaluation --> artifacts
  artifacts --> inference
  inference --> api
  continual --> api
  models --> api
```

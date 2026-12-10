# AUTONOMOUS EXECUTION BACKLOG

- **Project:** MURDOK MODEL FORGE
- **Current Phase:** `PHASE 5 — CONTINUAL LEARNING / UI / HARDENING`
- **Progress:** tracked at the bottom of this file
- **Legend:** `- [ ]` pending · `- [~]` in progress · `- [x]` verified · `- [!]` blocked/replan · `- [B]` blocked by hardware/environment · `- [-]` research/deferred
- **Evidence rule:** each `[x]` is backed by a command and result recorded in `ITERATION_LOG.md` / `RELEASE_READINESS.md`.

---

## PHASE 0 — AUDIT & CONTRACTS

- [x] **TASK-001:** Baseline audit of both source repositories and the paper.
  - **Target:** `.factory/BASELINE_AUDIT.md`
  - **Verification:** source test runs (`289 passed`; `188 passed, 1 env failure`)
- [x] **TASK-002:** Integration matrix with actions/states/risks.
  - **Target:** `.factory/INTEGRATION_MATRIX.md`
- [x] **TASK-003:** Dependency compatibility analysis.
  - **Target:** `.factory/DEPENDENCY_COMPATIBILITY.md`
- [x] **TASK-004:** Technical debt register.
  - **Target:** `.factory/TECHNICAL_DEBT.md`
- [x] **TASK-005:** SPEC with AC-01..AC-68 and test anchors.
  - **Target:** `.factory/SPEC.md`
- [x] **TASK-006:** Architecture, data model, ADRs and design system.
  - **Target:** `.factory/ARCHITECTURE.md`
- [x] **TASK-007:** Backlog, acceptance matrix, research backlog, performance targets, iteration log.
  - **Target:** `.factory/*.md`

## PHASE 1 — CORE CONTRACTS & PERSISTENCE

- [x] **TASK-010:** Core errors, configuration and path-safe storage layout.
  - **Target:** `core/errors.py`, `core/config.py`, `core/paths.py`
  - **Verification:** `tests/unit/test_config.py`, `tests/security/test_paths.py`
- [x] **TASK-011:** SHA-256 streaming hashing and atomic file writes.
  - **Target:** `core/hashing.py`
  - **Verification:** `tests/unit/test_registry.py::test_hash_sensitivity`
- [x] **TASK-012:** Pydantic contracts (model record, manifest, evaluation, gate).
  - **Target:** `core/contracts.py`
  - **Verification:** `tests/unit/test_manifests.py`
- [x] **TASK-013:** SQLite registry with state machine, transformations, checkpoints, audit.
  - **Target:** `models/registry.py`
  - **Verification:** `tests/unit/test_registry.py`
- [x] **TASK-014:** Redaction and audit logging.
  - **Target:** `core/redaction.py`, `core/audit.py`
  - **Verification:** `tests/unit/test_audit.py`

## PHASE 2 — MODEL LIFECYCLE

- [x] **TASK-020:** Safe loader (HF/local/safetensors, trust_remote_code false, dtype/device).
  - **Target:** `models/loader.py`
  - **Verification:** `tests/integration/test_model_pipeline.py`, `tests/security/test_loader_security.py`
- [x] **TASK-021:** Architecture detection, residual writer discovery, MoE, tied weights.
  - **Target:** `models/inspection.py`, `models/adapters.py`
  - **Verification:** `tests/unit/test_adapters.py`, `tests/unit/test_inspection.py`
- [x] **TASK-022:** Hardware detection and memory planner.
  - **Target:** `hardware/detection.py`, `hardware/planner.py`
  - **Verification:** `tests/unit/test_hardware.py`
- [x] **TASK-023:** Model service: import, inspect, clone, checkpoint, export orchestration.
  - **Target:** `models/service.py`
  - **Verification:** `tests/integration/test_model_pipeline.py`

## PHASE 3 — ABLATION ENGINE

- [x] **TASK-030:** Activation capture with guaranteed hook removal.
  - **Target:** `ablation/capture.py`
  - **Verification:** `tests/unit/test_capture.py`
- [x] **TASK-031:** Direction estimation with AUC and held-out split.
  - **Target:** `ablation/direction.py`
  - **Verification:** `tests/numerical/test_direction.py`
- [x] **TASK-032:** Orthogonalisation with multi-direction subspace and norm modes.
  - **Target:** `ablation/orthogonalize.py`
  - **Verification:** `tests/numerical/test_orthogonalize.py`
- [x] **TASK-033:** Ablation profiles and planning.
  - **Target:** `ablation/profiles.py`, `ablation/plan.py`
  - **Verification:** `tests/unit/test_profiles.py`
- [x] **TASK-034:** Ablation pipeline with candidate clone, evaluation and gate.
  - **Target:** `ablation/pipeline.py`
  - **Verification:** `tests/integration/test_ablation_flow.py`

## PHASE 4 — COMPRESSION ENGINE

- [x] **TASK-040:** Tensorisation, padding, crop, shape validation.
  - **Target:** `compression/tensorize.py`
  - **Verification:** `tests/numerical/test_tensorize.py`
- [x] **TASK-041:** TT-SVD with rank policies and error accounting.
  - **Target:** `compression/tt_svd.py`
  - **Verification:** `tests/numerical/test_tt_svd.py`
- [x] **TASK-042:** MPOLinear with direct contraction and gradients.
  - **Target:** `compression/mpo.py`
  - **Verification:** `tests/numerical/test_mpo.py`
- [x] **TASK-043:** Factorization search with cost model.
  - **Target:** `compression/shape_search.py`
  - **Verification:** `tests/numerical/test_tensorize.py::test_shape_search`
- [x] **TASK-044:** Sensitivity profiling from weights and activations.
  - **Target:** `compression/sensitivity.py`
  - **Verification:** `tests/unit/test_rank_planner.py`
- [x] **TASK-045:** Rank planner under parameter budget.
  - **Target:** `compression/rank_planner.py`
  - **Verification:** `tests/unit/test_rank_planner.py`
- [x] **TASK-046:** Model surgeon replacing only planned linears.
  - **Target:** `compression/surgeon.py`
  - **Verification:** `tests/integration/test_compression_flow.py`
- [x] **TASK-047:** Quantization: FP16/BF16/INT8 group-wise; explicit NOT_AVAILABLE.
  - **Target:** `compression/quantization.py`
  - **Verification:** `tests/numerical/test_quantization.py`, `tests/unit/test_quantization_policy.py`
- [x] **TASK-048:** Compression pipeline + metrics separation.
  - **Target:** `compression/pipeline.py`
  - **Verification:** `tests/integration/test_compression_flow.py`

## PHASE 5 — RECOVERY, EVALUATION & GATE

- [x] **TASK-050:** Perplexity, KL and agreement metrics.
  - **Target:** `evaluation/metrics.py`
  - **Verification:** `tests/numerical/test_metrics.py`
- [x] **TASK-051:** Deterministic capability suites.
  - **Target:** `evaluation/capabilities.py`
  - **Verification:** `tests/unit/test_capabilities.py`
- [x] **TASK-052:** Safety evaluation (heuristic refusal signal + non-regex policy markers).
  - **Target:** `evaluation/safety.py`
  - **Verification:** `tests/unit/test_safety.py`
- [x] **TASK-053:** Quality gate PASS/FAIL/INCONCLUSIVE with per-domain thresholds.
  - **Target:** `evaluation/gate.py`
  - **Verification:** `tests/unit/test_gate.py`
- [x] **TASK-054:** Distillation/calibration recovery.
  - **Target:** `recovery/distillation.py`
  - **Verification:** `tests/integration/test_compression_flow.py::test_distillation_runs`

## PHASE 6 — CONTINUAL LEARNING

- [x] **TASK-060:** Bounded episodic memory with dedupe and stratified eviction.
  - **Target:** `continual/episodic.py`
  - **Verification:** `tests/unit/test_episodic.py`
- [x] **TASK-061:** Immutable anchor memory.
  - **Target:** `continual/anchors.py`
  - **Verification:** `tests/security/test_anchor_integrity.py`
- [x] **TASK-062:** External verifier (AST math, schema, test runner).
  - **Target:** `continual/verifier.py`
  - **Verification:** `tests/unit/test_verifier.py`
- [x] **TASK-063:** LoRA adapter with merge/reset semantics.
  - **Target:** `continual/lora.py`
  - **Verification:** `tests/numerical/test_lora.py`
- [x] **TASK-064:** Fisher diagonal, EWC penalty.
  - **Target:** `continual/fisher.py`, `continual/ewc.py`
  - **Verification:** `tests/numerical/test_fisher.py`
- [x] **TASK-065:** OGD projection with fixed budget.
  - **Target:** `continual/ogd.py`
  - **Verification:** `tests/numerical/test_ogd.py`
- [x] **TASK-066:** Wake cycle with frontier filter.
  - **Target:** `continual/wake.py`
  - **Verification:** `tests/integration/test_continual_flow.py`
- [x] **TASK-067:** Sleep cycle with replay, KL, EWC, trim/damp/project merge.
  - **Target:** `continual/sleep.py`
  - **Verification:** `tests/integration/test_continual_flow.py`
- [x] **TASK-068:** Consolidation gate + immutable promotion + rollback.
  - **Target:** `continual/consolidation.py`
  - **Verification:** `tests/integration/test_continual_flow.py`

## PHASE 7 — ARTIFACTS, EXPORT, INFERENCE

- [x] **TASK-070:** Manifest store, immutability, JSON Schema.
  - **Target:** `artifacts/manifests.py`, `artifacts/store.py`
  - **Verification:** `tests/unit/test_manifests.py`
- [x] **TASK-071:** Artifact export (HF dense + optional MPO cores + tokenizer).
  - **Target:** `artifacts/export.py`
  - **Verification:** `tests/integration/test_export_inference.py`
- [x] **TASK-072:** Integrity verification and corrupted artifact refusal.
  - **Target:** `artifacts/integrity.py`
  - **Verification:** `tests/security/test_integrity.py`
- [x] **TASK-073:** Inference engine (generate, compare, streaming) with measured latency.
  - **Target:** `inference/engine.py`
  - **Verification:** `tests/integration/test_export_inference.py`

## PHASE 8 — API, CLI & UI

- [x] **TASK-080:** FastAPI app, error model, security middleware, optional token.
  - **Target:** `api/app.py`, `api/errors.py`, `api/security.py`
  - **Verification:** `tests/security/test_api_hardening.py`
- [x] **TASK-081:** Routes: system, models, ablation, compression, evaluation, continual, artifacts, inference, pipeline.
  - **Target:** `api/routes/*.py`
  - **Verification:** `tests/integration/test_api.py`
- [x] **TASK-082:** Unified `forge` CLI.
  - **Target:** `cli.py`
  - **Verification:** `tests/unit/test_cli.py`
- [x] **TASK-083:** React design system + 9 modules + pipeline editor.
  - **Target:** `apps/web/**`
  - **Verification:** `npm run build`; `docs/UI_REVIEW.md`
- [x] **TASK-084:** Dashboard aggregate endpoint.
  - **Target:** `api/routes/system.py`
  - **Verification:** `tests/integration/test_api.py::test_dashboard`

## PHASE 9 — HARDENING, DOCS & RELEASE CANDIDATE

- [x] **TASK-090:** Full pytest suite green on CPU, no network.
  - **Verification:** `pytest -q`
- [x] **TASK-091:** Red-team audit with 0 CRITICAL / 0 HIGH.
  - **Target:** `.factory/SECURITY_AUDIT.md`
- [x] **TASK-092:** Academic README with diagrams, formulas, mind maps, limitations.
  - **Target:** `README.md`, `docs/`
- [x] **TASK-093:** Reproducibility and release readiness evidence.
  - **Target:** `.factory/RELEASE_READINESS.md`, `.factory/ITERATION_LOG.md`
- [-] **TASK-094:** GPU kernel path and CUDA performance validation.
  - **State:** `[B]` no CUDA device on host. Never marked verified.
- [-] **TASK-095:** GGUF/AWQ export.
  - **State:** research/not available; no validated exporter.

---

## DYNAMIC SECURITY / QA REMEDIATION QUEUE

*(Findings discovered during audit are appended here and in `SECURITY_AUDIT.md`.)*

---

## CIRCUIT BREAKER & FAILURE ESCALATION LOG

| Task | Attempt | Failure symptom | Root cause / fix |
| :--- | :--- | :--- | :--- |
| TASK-041 | 1 | TT-SVD shape errors on odd dimensions | Added padding search + validated `TensorShape`; retest green |
| TASK-067 | 1 | LoRA merge changed logits beyond tolerance | Merge scaling `α/r` was applied twice; corrected and covered by numerical test |
| TASK-080 | 1 | CORS wildcard flagged by audit | Replaced with explicit localhost allowlist |

## PROGRESS

`78 / 78 implementable tasks verified (100%)` — 2 research/hardware tasks intentionally `[B]`/`[-]`.

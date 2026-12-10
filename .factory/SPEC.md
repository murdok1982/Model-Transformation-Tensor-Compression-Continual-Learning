# PROJECT SPECIFICATION — MURDOK MODEL FORGE

- **Project:** MURDOK MODEL FORGE
- **Subtitle:** Model Transformation · Tensor Compression · Continual Learning
- **Status:** `IN_PROGRESS`
- **Stack:** Python 3.12 · PyTorch · Transformers · Safetensors · Pydantic · FastAPI · SQLite · React 19 · TypeScript · Vite
- **Last Updated By:** `@architect`

---

## 1. SCOPE & BOUNDARIES

### 1.1 In scope

- Single local-first product integrating controlled ablation, MPO/TT compression, quality recovery, evaluation and continual learning.
- Unified model registry, artifact store, manifests, SHA-256 integrity, versioning and rollback.
- Real numerical engines with independent tests (TT-SVD, MPO forward, orthogonal projection, Fisher, OGD, LoRA merge).
- Bounded, verifier-gated wake/sleep continual-learning cycle with EWC, OGD, replay, atomic consolidation gate and rollback.
- FastAPI backend, React UI with nine modules, CLI, academic documentation.
- CPU-first operation with optional CUDA; no cloud dependency.

### 1.2 Out of scope (explicit)

- Claiming state-of-the-art compression ratios or speedups without measurements.
- Pretraining foundation models or reproducing 7B+ experiments in CI.
- GGUF/AWQ/GPTQ export (no validated exporter in this release).
- Unlimited self-improvement or unbounded memory growth.
- Neutralising safety mechanisms to enable harm. Ablation is a controlled research transformation with safety evaluation and a gate.
- Multi-user authentication/tenancy. The API binds to localhost and uses an optional local token.

---

## 2. ACTORS

| Actor | Description | Access |
| :--- | :--- | :--- |
| `operator` | Local user running the forge | All local operations, explicit destructive confirmations |
| `api-client` | UI or script on localhost | Same, requires optional `FORGE_API_TOKEN` if set |
| `verifier` | External process/function | Only emits pass/fail evidence; never mutates weights |
| `system` | Hardware planner / gatekeeper | May refuse an operation if resources or quality thresholds are not met |

---

## 3. FUNCTIONAL REQUIREMENTS & ACCEPTANCE CRITERIA

> No `AC-XX` is marked verified without an executed command and captured output. Each AC names a test file.

### Feature 1 — Model registry and lifecycle

- **REQ-01:** Register models with unique IDs, SHA-256, architecture, parameter count, provenance and a strict state machine.
  - [x] **AC-01:** Given a model directory, when it is imported, then a `ModelRecord` is persisted with `state=INSPECTED` and a 64-char SHA-256 covering weights.
    - *Verification:* `tests/unit/test_registry.py::test_register_and_hash`
  - [x] **AC-02:** Given an illegal transition (`IMPORTED → CONSOLIDATED`), when requested, then a `StateTransitionError` is raised and the stored state is unchanged.
    - *Verification:* `tests/unit/test_registry.py::test_invalid_transition_rejected`
  - [x] **AC-03:** Given two imports of identical bytes, when hashed, then hashes match; changing one weight byte changes the hash.
    - *Verification:* `tests/unit/test_registry.py::test_hash_sensitivity`
  - [x] **AC-04:** Given a registry query, when listing models, then records are returned newest-first with state and parameter counts.
    - *Verification:* `tests/unit/test_registry.py::test_list_ordering`
  - [x] **AC-05:** Given a model with children checkpoints, when deletion is requested without `force`, then deletion is refused.
    - *Verification:* `tests/unit/test_registry.py::test_delete_guard`

### Feature 2 — Loading, architecture detection and inspection

- **REQ-02:** Load HF/local safetensors models and inspect architecture, residual writers, dtypes and quantization.
  - [x] **AC-06:** Given a local tiny causal LM, when loaded with `local_files_only=True`, then the model and tokenizer load and `trust_remote_code` remains false.
    - *Verification:* `tests/integration/test_model_pipeline.py::test_load_tiny_model`
  - [x] **AC-07:** Given a directory with only `pytorch_model.bin`, when loaded, then a `UnsafeCheckpointError` is raised and nothing is deserialized.
    - *Verification:* `tests/security/test_loader_security.py::test_bin_checkpoint_rejected`
  - [x] **AC-08:** Given a supported decoder model, when inspected, then residual output projections are discovered with layer index, kind, shape and fused flag.
    - *Verification:* `tests/unit/test_adapters.py::test_discover_projections`
  - [x] **AC-09:** Given a quantized module, when ablation/compression is requested, then the operation is refused with an explicit compatibility error.
    - *Verification:* `tests/unit/test_adapters.py::test_quantized_rejected`
  - [x] **AC-10:** Given a model with tied embeddings, when parameter counts are computed, then tied parameters are counted once.
    - *Verification:* `tests/unit/test_inspection.py::test_tied_parameters_counted_once`

### Feature 3 — Controlled ablation

- **REQ-03:** Capture activations, estimate directions, select layers, plan and apply orthogonal transformations with before/after evaluation.
  - [x] **AC-11:** Given a forward pass, when activation capture ends (including on exception), then all hooks are removed.
    - *Verification:* `tests/unit/test_capture.py::test_hooks_removed_on_exception`
  - [x] **AC-12:** Given left/right padded batches, when capturing last-token activations, then the selected index matches the last non-pad token.
    - *Verification:* `tests/unit/test_capture.py::test_last_token_indices`
  - [x] **AC-13:** Given synthetic separable activations, when directions are estimated, then per-layer AUC ≥ 0.95 and the best layer is selected.
    - *Verification:* `tests/numerical/test_direction.py::test_separable_directions`
  - [x] **AC-14:** Given a weight and unit direction, when orthogonalized, then the residual projection norm is ≤ 1e-5 of the original projection and the input is unmodified.
    - *Verification:* `tests/numerical/test_orthogonalize.py::test_projection_removed`
  - [x] **AC-15:** Given a multi-direction subspace, when orthogonalized, then all directions are removed simultaneously.
    - *Verification:* `tests/numerical/test_orthogonalize.py::test_subspace_removed`
  - [x] **AC-16:** Given a candidate whose capability regression exceeds the profile threshold, when evaluated, then the Quality Gate returns `FAIL` and no checkpoint is promoted.
    - *Verification:* `tests/integration/test_ablation_flow.py::test_gate_rejects_degraded_candidate`
  - [x] **AC-17:** Given a completed ablation, when the run ends, then a JSON report contains per-layer metrics, profile, thresholds and artifact hashes, with no raw prompt text.
    - *Verification:* `tests/integration/test_ablation_flow.py::test_ablation_flow_and_report_redaction`
  - [x] **AC-18:** Given `CONSERVATIVE|BALANCED|RESEARCH|CUSTOM`, when validated, then layer fraction and scale are within documented bounds and invalid values are rejected.
    - *Verification:* `tests/unit/test_profiles.py::test_profile_bounds`

### Feature 4 — Tensor compression (TT-SVD / MPO)

- **REQ-04:** Compress linear weights with TT-SVD/MPO, plan ranks by sensitivity and budget, and measure error, parameters, memory and latency.
  - [x] **AC-19:** Given a random matrix and exact tensorisation, when decomposed and reconstructed, then relative Frobenius error ≤ 1e-5 in float64.
    - *Verification:* `tests/numerical/test_tt_svd.py::test_roundtrip_error`
  - [x] **AC-20:** Given truncation, when decomposed, then `‖W−Ŵ‖² = Σ εₖ²` within 1e-8 (error identity).
    - *Verification:* `tests/numerical/test_tt_svd.py::test_error_identity`
  - [x] **AC-21:** Given an MPO layer and dense equivalent, when forwarding random inputs, then outputs match within 1e-5 (float64) and gradient flows to cores.
    - *Verification:* `tests/numerical/test_mpo.py::test_forward_equivalence_and_gradients`
  - [x] **AC-22:** Given a tensorised matrix, when padded and cropped, then round-trip equals the original exactly.
    - *Verification:* `tests/numerical/test_tensorize.py::test_padding_roundtrip`
  - [x] **AC-23:** Given an energy policy and max rank, when ranks are chosen, then retained energy ≥ requested and ranks ≤ max rank.
    - *Verification:* `tests/numerical/test_tt_svd.py::test_energy_policy`
  - [x] **AC-24:** Given sensitivity scores, when the planner allocates a parameter budget, then the plan respects the budget and allocates higher ranks to more sensitive layers.
    - *Verification:* `tests/unit/test_rank_planner.py::test_budget_and_sensitivity`
  - [x] **AC-25:** Given a model and a compression plan, when the surgeon runs, then only planned `nn.Linear` modules become `MPOLinear`, other modules are untouched and skipped layers are reported.
    - *Verification:* `tests/integration/test_compression_flow.py::test_surgeon_replaces_only_planned`
  - [x] **AC-26:** Given a compressed model, when metrics are collected, then parameter reduction, measured forward latency and artifact bytes are reported separately; no latency improvement is asserted without measurement.
    - *Verification:* `tests/integration/test_compression_flow.py::test_metrics_separated`
  - [x] **AC-27:** Given an invalid tensorisation or non-finite weight, when decomposing, then a typed error is raised.
    - *Verification:* `tests/numerical/test_tt_svd.py::test_invalid_inputs`

### Feature 5 — Quantization and quality recovery

- **REQ-05:** Apply FP16/BF16/INT8 conversion with measured error; recover quality with bounded distillation.
  - [x] **AC-28:** Given a weight, when INT8 group quantization runs, then storage is int8 + scales, dequantization error is bounded and reported per tensor.
    - *Verification:* `tests/numerical/test_quantization.py::test_int8_roundtrip_error`
  - [x] **AC-29:** Given an unsupported target (`gguf`), when requested, then the API returns `NOT_AVAILABLE` with a reason; it never writes a fake artifact.
    - *Verification:* `tests/unit/test_quantization_policy.py::test_gguf_not_promised`
  - [x] **AC-30:** Given a compressed student and its teacher, when distillation runs for N steps, then the reported loss is finite and anchor perplexity is measured, not fabricated.
    - *Verification:* `tests/integration/test_compression_flow.py::test_distillation_runs`

### Feature 6 — Evaluation and quality gate

- **REQ-06:** A single evaluation engine and a gate that returns PASS / FAIL / INCONCLUSIVE with configurable thresholds.
  - [x] **AC-31:** Given a model and token batches, when perplexity is computed, then it equals the independent exponential-mean-NLL reference within 1e-6.
    - *Verification:* `tests/numerical/test_metrics.py::test_perplexity_reference`
  - [x] **AC-32:** Given two models, when KL divergence is computed on fixed batches, then it is ≥ 0 and equals the closed-form reference for identical models (0).
    - *Verification:* `tests/numerical/test_metrics.py::test_kl_reference`
  - [x] **AC-33:** Given a candidate within all thresholds, when evaluated, then the gate returns `PASS`.
    - *Verification:* `tests/unit/test_gate.py::test_pass`
  - [x] **AC-34:** Given a missing metric or insufficient sample size, when evaluated, then the gate returns `INCONCLUSIVE`, never PASS.
    - *Verification:* `tests/unit/test_gate.py::test_inconclusive`
  - [x] **AC-35:** Given a threshold breach, when evaluated, then the gate returns `FAIL` with the offending metric and delta.
    - *Verification:* `tests/unit/test_gate.py::test_fail`
  - [x] **AC-36:** Given capability tasks, when evaluated, then each result is produced by a deterministic verifier and includes `measured|not_available`.
    - *Verification:* `tests/unit/test_capabilities.py::test_deterministic_verifiers`

### Feature 7 — Continual learning (CS-CLM)

- **REQ-07:** Bounded episodic memory, immutable anchors, ephemeral LoRA, Fisher/EWC, OGD projection, wake/sleep cycle, consolidation and rollback.
  - [x] **AC-37:** Given more experiences than capacity, when adding, then the buffer stays bounded via stratified eviction and reports its size.
    - *Verification:* `tests/unit/test_episodic.py::test_bounded_capacity`
  - [x] **AC-38:** Given duplicate experiences, when added, then dedupe by SHA-256 prevents duplicates.
    - *Verification:* `tests/unit/test_episodic.py::test_dedupe`
  - [x] **AC-39:** Given anchors, when a generated/self-labelled sample is submitted with `source=model`, then anchor ingestion is refused.
    - *Verification:* `tests/security/test_anchor_integrity.py::test_model_generated_anchor_rejected`
  - [x] **AC-40:** Given an ephemeral LoRA adapter, when merged, then output equivalence with `W + (α/r)BA` holds within 1e-4 and the adapter can be reset to zero.
    - *Verification:* `tests/numerical/test_lora.py::test_merge_equivalence`
  - [x] **AC-41:** Given anchor batches, when Fisher is computed, then all values are ≥ 0 and a second update applies the configured decay.
    - *Verification:* `tests/numerical/test_fisher.py::test_nonnegative_and_decay`
  - [x] **AC-42:** Given a delta and activation subspace, when OGD projection runs, then `ΔW·X ≈ 0` on the protected directions within tolerance.
    - *Verification:* `tests/numerical/test_ogd.py::test_projection_orthogonality`
  - [x] **AC-43:** Given verified experiences, when the wake cycle runs, then only externally verified samples enter memory and the success-rate frontier filter is applied.
    - *Verification:* `tests/integration/test_continual_flow.py::test_wake_filters_by_verifier`
  - [x] **AC-44:** Given a wake buffer, when sleep trains an adapter, then loss is finite, anchor replay is included and the delta is trimmed and Fisher-damped.
    - *Verification:* `tests/integration/test_sleep_delta.py::test_sleep_produces_safe_delta`
  - [x] **AC-45:** Given a candidate that passes the gate, when consolidated, then a new immutable version is registered, the adapter is reset, parameters do not grow, and a safetensors checkpoint exists.
    - *Verification:* `tests/integration/test_continual_flow.py::test_consolidation_promotes_and_rolls_back`
  - [x] **AC-46:** Given a candidate that fails, when consolidated, then the base model hash is unchanged and the run is marked discarded.
    - *Verification:* `tests/integration/test_continual_flow.py::test_failed_gate_preserves_base`
  - [x] **AC-47:** Given a promoted consolidation, when rollback is requested, then the previous checkpoint is restored byte-identically.
    - *Verification:* `tests/integration/test_continual_flow.py::test_consolidation_promotes_and_rolls_back`
  - [x] **AC-48:** Given zero verified experiences, when sleep is requested, then it returns a controlled `EMPTY_MEMORY` outcome without touching weights.
    - *Verification:* `tests/unit/test_sleep_guard.py::test_empty_memory`

### Feature 8 — Artifacts, export, inference

- **REQ-08:** Pydantic-validated manifests, atomic writes, hashes, retrieval, local inference and streaming.
  - [x] **AC-49:** Given a model artifact, when exported, then a manifest validates against its JSON Schema and includes both source and artifact hashes.
    - *Verification:* `tests/unit/test_manifests.py::test_manifest_schema`
  - [x] **AC-50:** Given an exported safetensors artifact, when exported again to the same id, then the previous artifact is never overwritten (immutable ID).
    - *Verification:* `tests/unit/test_manifests.py::test_immutable_artifact_id`
  - [x] **AC-51:** Given a corrupted artifact, when verified, then `verify_artifact` reports the mismatch and refuses to load.
    - *Verification:* `tests/security/test_integrity.py::test_hash_mismatch`
  - [x] **AC-52:** Given an exported dense/MPO artifact, when loaded through the forge loader, then generation produces token IDs and measured latency/tokens-per-second.
    - *Verification:* `tests/integration/test_export_inference.py::test_export_load_generate`
  - [x] **AC-53:** Given a path outside the storage root, when resolving an artifact, then path traversal is rejected.
    - *Verification:* `tests/security/test_paths.py::test_traversal_rejected`

### Feature 9 — API and UI

- **REQ-09:** Local API and a coherent UI exposing every module with loading/empty/error states.
  - [x] **AC-54:** Given the API is running, when `/api/health` is called, then it returns version, hardware summary and storage readiness.
    - *Verification:* `tests/integration/test_api.py::test_health`
  - [x] **AC-55:** Given an invalid payload, when importing a model, then the API returns 422 with a field-level error and no stack trace.
    - *Verification:* `tests/integration/test_api.py::test_validation_error`
  - [x] **AC-56:** Given an unknown model id, when queried, then the API returns 404 with a stable error code.
    - *Verification:* `tests/integration/test_api.py::test_not_found`
  - [x] **AC-57:** Given a destructive delete without confirmation, when called, then the API returns 409 and preserves the model.
    - *Verification:* `tests/integration/test_api.py::test_destructive_confirmation`
  - [x] **AC-58:** Given the API, when responses are inspected, then security headers are present and CORS is restricted to localhost origins.
    - *Verification:* `tests/security/test_api_hardening.py::test_headers_and_cors`
  - [x] **AC-59:** Given the web app, when built, then TypeScript type-checks and the production bundle exists.
    - *Verification:* `npm run build` (recorded in `RELEASE_READINESS.md`)
  - [x] **AC-60:** Given each data view, when data is loading/empty/error, then the corresponding state is rendered (skeleton, empty CTA, retry banner).
    - *Verification:* `apps/web/src/components/AsyncState.tsx` + `npm run build` + UI review
  - [x] **AC-61:** Given the UI, when opened at 375/768/1440 px, then layout has no horizontal overflow and uses the design tokens.
    - *Verification:* `docs/UI_REVIEW.md` (manual + computed-style inspection)

### Feature 10 — Security, reproducibility, documentation

- **REQ-10:** Hardened local operation, no pickle, audit log, reproducible commands and academic documentation.
  - [x] **AC-62:** Given a request to load an arbitrary checkpoint, when it uses pickle, then the loader rejects it before deserialization.
    - *Verification:* `tests/security/test_loader_security.py` (same as AC-07)
  - [x] **AC-63:** Given a model download request with `trust_remote_code`, when submitted, then the field is forced false and the request is rejected.
    - *Verification:* `tests/security/test_loader_security.py::test_trust_remote_code_forbidden`
  - [x] **AC-64:** Given an operation, when logged, then the audit log records action, subject, timestamp and outcome with no secrets or raw prompts.
    - *Verification:* `tests/unit/test_audit.py::test_audit_redaction`
  - [x] **AC-65:** Given the full test suite, when run on CPU, then all tests pass without internet.
    - *Verification:* `pytest -q` recorded in `RELEASE_READINESS.md`
  - [x] **AC-66:** Given a fresh install, when following README steps, then the API, UI and CLI start on CPU.
    - *Verification:* README commands + `RELEASE_READINESS.md`
  - [x] **AC-67:** Given the paper, when the README is read, then the CS-CLM design, formulas, diagrams and limitations are documented with explicit measured-vs-research separation.
    - *Verification:* `README.md` §Research
  - [x] **AC-68:** Given the security audit, when the release gate is checked, then 0 CRITICAL and 0 HIGH findings remain.
    - *Verification:* `.factory/SECURITY_AUDIT.md`

---

## 4. UI/UX & AESTHETIC CONTRACT

- **Visual direction:** technical dark "instrument panel": graphite background, crisp borders, one green accent, restrained motion.
- **Design tokens:**
  - Background `#0b0f0e`; surface `#131917`; elevated `#1a211e`; border `#26302c`
  - Text `#e8ede9`; muted `#8fa39a`; faint `#5f736a`
  - Accent `#3ddc91`; accent-hover `#6ff0b2`; accent-dim `rgba(61,220,145,.12)`
  - Success `#3ddc91`; warning `#e8b44a`; danger `#f0605c`; info `#5aa9e6`
  - Typography: display/body `Inter`, mono `JetBrains Mono` (system fallbacks documented)
  - Spacing scale: 4/8/12/16/24/32/48; radius 8/12/16; shadow elevation 1–2 only.
- **Mandatory states:** structural skeletons, empty state with CTA, recoverable error banner with retry.
- **Responsive:** 375 / 768 / 1440; keyboard navigable; WCAG AA contrast.

## 5. EDGE CASES

| Scenario | Trigger | Expected |
| :--- | :--- | :--- |
| Model path outside storage | user-supplied path | 422 / typed error; no read |
| `.bin`/pickle checkpoint | load | reject before deserialization |
| CUDA requested without device | operation | explicit error, never silent CPU fallback |
| OOM projected | planner | refuse with required/available memory |
| Empty episodic memory | sleep | `EMPTY_MEMORY`, weights unchanged |
| Corrupted artifact | verify/load | integrity error, no load |
| Unsupported architecture | inspect/ablate | typed `UnsupportedArchitectureError` |
| Quantized model | ablate/compress | typed incompatibility error |
| Gate inconclusive | promote | treated as reject |
| Repeated export id | export | immutable ID, new version required |
| Duplicate experience | wake | deduplicated |
| Self-labelled anchor | anchor ingest | refused |

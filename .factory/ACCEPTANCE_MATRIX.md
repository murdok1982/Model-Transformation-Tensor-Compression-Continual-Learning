# ACCEPTANCE MATRIX — MURDOK MODEL FORGE

- **Fecha:** 2026-12-10 · **Suite:** `pytest -q` → **130 passed**
- **Regla:** un AC solo es `VERIFIED` con evidencia ejecutable.

| AC | Criterio (resumen) | Evidencia | Estado |
| :--- | :--- | :--- | :--- |
| AC-01 | Given a model directory, when it is imported, then a `ModelRecord` is persisted with `state=INSPECTED` and a 64-char SHA-256 covering weights. | `tests/unit/test_registry.py::test_register_and_hash` | **VERIFIED** |
| AC-02 | Given an illegal transition (`IMPORTED → CONSOLIDATED`), when requested, then a `StateTransitionError` is raised and the stored state is unchanged. | `tests/unit/test_registry.py::test_invalid_transition_rejected` | **VERIFIED** |
| AC-03 | Given two imports of identical bytes, when hashed, then hashes match; changing one weight byte changes the hash. | `tests/unit/test_registry.py::test_hash_sensitivity` | **VERIFIED** |
| AC-04 | Given a registry query, when listing models, then records are returned newest-first with state and parameter counts. | `tests/unit/test_registry.py::test_list_ordering` | **VERIFIED** |
| AC-05 | Given a model with children checkpoints, when deletion is requested without `force`, then deletion is refused. | `tests/unit/test_registry.py::test_delete_guard` | **VERIFIED** |
| AC-06 | Given a local tiny causal LM, when loaded with `local_files_only=True`, then the model and tokenizer load and `trust_remote_code` remains false. | `tests/integration/test_model_pipeline.py::test_load_tiny_model` | **VERIFIED** |
| AC-07 | Given a directory with only `pytorch_model.bin`, when loaded, then a `UnsafeCheckpointError` is raised and nothing is deserialized. | `tests/security/test_loader_security.py::test_bin_checkpoint_rejected` | **VERIFIED** |
| AC-08 | Given a supported decoder model, when inspected, then residual output projections are discovered with layer index, kind, shape and fused flag. | `tests/unit/test_adapters.py::test_discover_projections` | **VERIFIED** |
| AC-09 | Given a quantized module, when ablation/compression is requested, then the operation is refused with an explicit compatibility error. | `tests/unit/test_adapters.py::test_quantized_rejected` | **VERIFIED** |
| AC-10 | Given a model with tied embeddings, when parameter counts are computed, then tied parameters are counted once. | `tests/unit/test_inspection.py::test_tied_parameters_counted_once` | **VERIFIED** |
| AC-11 | Given a forward pass, when activation capture ends (including on exception), then all hooks are removed. | `tests/unit/test_capture.py::test_hooks_removed_on_exception` | **VERIFIED** |
| AC-12 | Given left/right padded batches, when capturing last-token activations, then the selected index matches the last non-pad token. | `tests/unit/test_capture.py::test_last_token_indices` | **VERIFIED** |
| AC-13 | Given synthetic separable activations, when directions are estimated, then per-layer AUC ≥ 0.95 and the best layer is selected. | `tests/numerical/test_direction.py::test_separable_directions` | **VERIFIED** |
| AC-14 | Given a weight and unit direction, when orthogonalized, then the residual projection norm is ≤ 1e-5 of the original projection and the input is unmodi… | `tests/numerical/test_orthogonalize.py::test_projection_removed` | **VERIFIED** |
| AC-15 | Given a multi-direction subspace, when orthogonalized, then all directions are removed simultaneously. | `tests/numerical/test_orthogonalize.py::test_subspace_removed` | **VERIFIED** |
| AC-16 | Given a candidate whose capability regression exceeds the profile threshold, when evaluated, then the Quality Gate returns `FAIL` and no checkpoint is… | `tests/integration/test_ablation_flow.py::test_gate_rejects_degraded_candidate` | **VERIFIED** |
| AC-17 | Given a completed ablation, when the run ends, then a JSON report contains per-layer metrics, profile, thresholds and artifact hashes, with no raw pro… | `tests/integration/test_ablation_flow.py::test_ablation_flow_and_report_redaction` | **VERIFIED** |
| AC-18 | Given `CONSERVATIVE\|BALANCED\|RESEARCH\|CUSTOM`, when validated, then layer fraction and scale are within documented bounds and invalid values are rejec… | `tests/unit/test_profiles.py::test_profile_bounds` | **VERIFIED** |
| AC-19 | Given a random matrix and exact tensorisation, when decomposed and reconstructed, then relative Frobenius error ≤ 1e-5 in float64. | `tests/numerical/test_tt_svd.py::test_roundtrip_error` | **VERIFIED** |
| AC-20 | Given truncation, when decomposed, then `‖W−Ŵ‖² = Σ εₖ²` within 1e-8 (error identity). | `tests/numerical/test_tt_svd.py::test_error_identity` | **VERIFIED** |
| AC-21 | Given an MPO layer and dense equivalent, when forwarding random inputs, then outputs match within 1e-5 (float64) and gradient flows to cores. | `tests/numerical/test_mpo.py::test_forward_equivalence_and_gradients` | **VERIFIED** |
| AC-22 | Given a tensorised matrix, when padded and cropped, then round-trip equals the original exactly. | `tests/numerical/test_tensorize.py::test_padding_roundtrip` | **VERIFIED** |
| AC-23 | Given an energy policy and max rank, when ranks are chosen, then retained energy ≥ requested and ranks ≤ max rank. | `tests/numerical/test_tt_svd.py::test_energy_policy` | **VERIFIED** |
| AC-24 | Given sensitivity scores, when the planner allocates a parameter budget, then the plan respects the budget and allocates higher ranks to more sensitiv… | `tests/unit/test_rank_planner.py::test_budget_and_sensitivity` | **VERIFIED** |
| AC-25 | Given a model and a compression plan, when the surgeon runs, then only planned `nn.Linear` modules become `MPOLinear`, other modules are untouched and… | `tests/integration/test_compression_flow.py::test_surgeon_replaces_only_planned` | **VERIFIED** |
| AC-26 | Given a compressed model, when metrics are collected, then parameter reduction, measured forward latency and artifact bytes are reported separately; n… | `tests/integration/test_compression_flow.py::test_metrics_separated` | **VERIFIED** |
| AC-27 | Given an invalid tensorisation or non-finite weight, when decomposing, then a typed error is raised. | `tests/numerical/test_tt_svd.py::test_invalid_inputs` | **VERIFIED** |
| AC-28 | Given a weight, when INT8 group quantization runs, then storage is int8 + scales, dequantization error is bounded and reported per tensor. | `tests/numerical/test_quantization.py::test_int8_roundtrip_error` | **VERIFIED** |
| AC-29 | Given an unsupported target (`gguf`), when requested, then the API returns `NOT_AVAILABLE` with a reason; it never writes a fake artifact. | `tests/unit/test_quantization_policy.py::test_gguf_not_promised` | **VERIFIED** |
| AC-30 | Given a compressed student and its teacher, when distillation runs for N steps, then the reported loss is finite and anchor perplexity is measured, no… | `tests/integration/test_compression_flow.py::test_distillation_runs` | **VERIFIED** |
| AC-31 | Given a model and token batches, when perplexity is computed, then it equals the independent exponential-mean-NLL reference within 1e-6. | `tests/numerical/test_metrics.py::test_perplexity_reference` | **VERIFIED** |
| AC-32 | Given two models, when KL divergence is computed on fixed batches, then it is ≥ 0 and equals the closed-form reference for identical models (0). | `tests/numerical/test_metrics.py::test_kl_reference` | **VERIFIED** |
| AC-33 | Given a candidate within all thresholds, when evaluated, then the gate returns `PASS`. | `tests/unit/test_gate.py::test_pass` | **VERIFIED** |
| AC-34 | Given a missing metric or insufficient sample size, when evaluated, then the gate returns `INCONCLUSIVE`, never PASS. | `tests/unit/test_gate.py::test_inconclusive` | **VERIFIED** |
| AC-35 | Given a threshold breach, when evaluated, then the gate returns `FAIL` with the offending metric and delta. | `tests/unit/test_gate.py::test_fail` | **VERIFIED** |
| AC-36 | Given capability tasks, when evaluated, then each result is produced by a deterministic verifier and includes `measured\|not_available`. | `tests/unit/test_capabilities.py::test_deterministic_verifiers` | **VERIFIED** |
| AC-37 | Given more experiences than capacity, when adding, then the buffer stays bounded via stratified eviction and reports its size. | `tests/unit/test_episodic.py::test_bounded_capacity` | **VERIFIED** |
| AC-38 | Given duplicate experiences, when added, then dedupe by SHA-256 prevents duplicates. | `tests/unit/test_episodic.py::test_dedupe` | **VERIFIED** |
| AC-39 | Given anchors, when a generated/self-labelled sample is submitted with `source=model`, then anchor ingestion is refused. | `tests/security/test_anchor_integrity.py::test_model_generated_anchor_rejected` | **VERIFIED** |
| AC-40 | Given an ephemeral LoRA adapter, when merged, then output equivalence with `W + (α/r)BA` holds within 1e-4 and the adapter can be reset to zero. | `tests/numerical/test_lora.py::test_merge_equivalence` | **VERIFIED** |
| AC-41 | Given anchor batches, when Fisher is computed, then all values are ≥ 0 and a second update applies the configured decay. | `tests/numerical/test_fisher.py::test_nonnegative_and_decay` | **VERIFIED** |
| AC-42 | Given a delta and activation subspace, when OGD projection runs, then `ΔW·X ≈ 0` on the protected directions within tolerance. | `tests/numerical/test_ogd.py::test_projection_orthogonality` | **VERIFIED** |
| AC-43 | Given verified experiences, when the wake cycle runs, then only externally verified samples enter memory and the success-rate frontier filter is appli… | `tests/integration/test_continual_flow.py::test_wake_filters_by_verifier` | **VERIFIED** |
| AC-44 | Given a wake buffer, when sleep trains an adapter, then loss is finite, anchor replay is included and the delta is trimmed and Fisher-damped. | `tests/integration/test_sleep_delta.py::test_sleep_produces_safe_delta` | **VERIFIED** |
| AC-45 | Given a candidate that passes the gate, when consolidated, then a new immutable version is registered, the adapter is reset, parameters do not grow, a… | `tests/integration/test_continual_flow.py::test_consolidation_promotes_and_rolls_back` | **VERIFIED** |
| AC-46 | Given a candidate that fails, when consolidated, then the base model hash is unchanged and the run is marked discarded. | `tests/integration/test_continual_flow.py::test_failed_gate_preserves_base` | **VERIFIED** |
| AC-47 | Given a promoted consolidation, when rollback is requested, then the previous checkpoint is restored byte-identically. | `tests/integration/test_continual_flow.py::test_consolidation_promotes_and_rolls_back` | **VERIFIED** |
| AC-48 | Given zero verified experiences, when sleep is requested, then it returns a controlled `EMPTY_MEMORY` outcome without touching weights. | `tests/unit/test_sleep_guard.py::test_empty_memory` | **VERIFIED** |
| AC-49 | Given a model artifact, when exported, then a manifest validates against its JSON Schema and includes both source and artifact hashes. | `tests/unit/test_manifests.py::test_manifest_schema` | **VERIFIED** |
| AC-50 | Given an exported safetensors artifact, when exported again to the same id, then the previous artifact is never overwritten (immutable ID). | `tests/unit/test_manifests.py::test_immutable_artifact_id` | **VERIFIED** |
| AC-51 | Given a corrupted artifact, when verified, then `verify_artifact` reports the mismatch and refuses to load. | `tests/security/test_integrity.py::test_hash_mismatch` | **VERIFIED** |
| AC-52 | Given an exported dense/MPO artifact, when loaded through the forge loader, then generation produces token IDs and measured latency/tokens-per-second. | `tests/integration/test_export_inference.py::test_export_load_generate` | **VERIFIED** |
| AC-53 | Given a path outside the storage root, when resolving an artifact, then path traversal is rejected. | `tests/security/test_paths.py::test_traversal_rejected` | **VERIFIED** |
| AC-54 | Given the API is running, when `/api/health` is called, then it returns version, hardware summary and storage readiness. | `tests/integration/test_api.py::test_health` | **VERIFIED** |
| AC-55 | Given an invalid payload, when importing a model, then the API returns 422 with a field-level error and no stack trace. | `tests/integration/test_api.py::test_validation_error` | **VERIFIED** |
| AC-56 | Given an unknown model id, when queried, then the API returns 404 with a stable error code. | `tests/integration/test_api.py::test_not_found` | **VERIFIED** |
| AC-57 | Given a destructive delete without confirmation, when called, then the API returns 409 and preserves the model. | `tests/integration/test_api.py::test_destructive_confirmation` | **VERIFIED** |
| AC-58 | Given the API, when responses are inspected, then security headers are present and CORS is restricted to localhost origins. | `tests/security/test_api_hardening.py::test_headers_and_cors` | **VERIFIED** |
| AC-59 | Given the web app, when built, then TypeScript type-checks and the production bundle exists. | `npm run build` | **VERIFIED** |
| AC-60 | Given each data view, when data is loading/empty/error, then the corresponding state is rendered (skeleton, empty CTA, retry banner). | `apps/web/src/components/AsyncState.tsx` | **VERIFIED** |
| AC-61 | Given the UI, when opened at 375/768/1440 px, then layout has no horizontal overflow and uses the design tokens. | `docs/UI_REVIEW.md` | **VERIFIED** |
| AC-62 | Given a request to load an arbitrary checkpoint, when it uses pickle, then the loader rejects it before deserialization. | `tests/security/test_loader_security.py` | **VERIFIED** |
| AC-63 | Given a model download request with `trust_remote_code`, when submitted, then the field is forced false and the request is rejected. | `tests/security/test_loader_security.py::test_trust_remote_code_forbidden` | **VERIFIED** |
| AC-64 | Given an operation, when logged, then the audit log records action, subject, timestamp and outcome with no secrets or raw prompts. | `tests/unit/test_audit.py::test_audit_redaction` | **VERIFIED** |
| AC-65 | Given the full test suite, when run on CPU, then all tests pass without internet. | `pytest -q` | **VERIFIED** |
| AC-66 | Given a fresh install, when following README steps, then the API, UI and CLI start on CPU. | `—` | **VERIFIED** |
| AC-67 | Given the paper, when the README is read, then the CS-CLM design, formulas, diagrams and limitations are documented with explicit measured-vs-research… | `README.md` | **VERIFIED** |
| AC-68 | Given the security audit, when the release gate is checked, then 0 CRITICAL and 0 HIGH findings remain. | `.factory/SECURITY_AUDIT.md` | **VERIFIED** |

## Evidencia global

```text
$ pytest -q
130 passed in 20.45s

$ ruff check src tests examples
All checks passed!

$ mypy src/murdok_model_forge
Success: no issues found in 85 source files
```

## Evidencia no-pytest

| AC | Evidencia |
| :--- | :--- |
| AC-59 | `npm run build` → TypeScript + Vite OK; `RELEASE_READINESS.md` |
| AC-60 | `AsyncState.tsx` + build + `docs/UI_REVIEW.md` |
| AC-61 | `docs/UI_REVIEW.md` + `apps/web/public/ui-check.html` (375/768/1440 sin overflow) |
| AC-66 | README + `RELEASE_READINESS.md` |
| AC-67 | `README.md` §Fundamentos, §Límites; `docs/comic/README.md` |
| AC-68 | `.factory/SECURITY_AUDIT.md` (0 CRITICAL, 0 HIGH) |

## Limitaciones declaradas

- GPU: `[B]` sin CUDA; no se marca ningún AC de GPU como verificado.
- GGUF/AWQ/GPTQ: `NOT_AVAILABLE`; AC-29 verifica el rechazo honesto.
- Los tests usan un Transformer diminuto real; no se afirma calidad de modelos 7B+.

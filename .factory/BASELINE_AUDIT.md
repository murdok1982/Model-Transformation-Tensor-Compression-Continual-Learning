# BASELINE AUDIT — SOURCE REPOSITORIES

- **Date:** 2026-12-10
- **Auditor:** Principal Architect / QA (Phase 0)
- **Sources inspected read-only:**
  - `TensorCompact-Engine` @ `7719d55` (Apache-2.0)
  - `Abliteration` @ `74bbf28` (MIT)
  - `LLMs Auto-mejorables Constantes.pdf` (owner-supplied study)
- **Rule applied:** a feature is only "implemented" if it has executable code and a test that exercises it. Documentation alone is not evidence.

---

## 1. INVENTORY

| Metric | TensorCompact-Engine | Abliteration |
| :--- | ---: | ---: |
| Files (excl. `.git`) | 439 | 215 |
| Python LOC | 17,234 | 8,111 |
| Python source modules | 94 | 31 |
| Test files | 51 | 16 |
| Declared acceptance criteria | 144 | ~26 |
| Declared tasks | 98 (93 verified) | 24 (24 verified) |
| License | Apache-2.0 | MIT |
| Python target | `>=3.11,<3.13` | `>=3.10` |
| Core deps | torch 2.9, numpy, safetensors, pydantic, typer, pyyaml, psutil, rich | torch 2.1, transformers, accelerate, safetensors, tqdm |
| Packaging | hatchling, `tensorcompact` CLI | hatchling, `abliterate` CLI |

### 1.1 TensorCompact-Engine — what is real

Verified by reading the source and running the suite in a shared CPU environment:

- **TT-SVD** (`math/svd_decomposer.py`): left/right/balanced sweeps, rank policies `FIXED|ENERGY|TOLERANCE|BUDGET`, explicit error accounting (`per_step_error` = εₖ), padding records. Genuine implementation.
- **Tensorisation** (`math/tensorize.py`): normative interleaved index convention, padding/cropping, exact round-trip. Genuine.
- **MPO layer** (`math/mpo_linear.py`): direct contraction without materialising dense weights; dtype mismatch fails closed. Genuine.
- **Shape search** (`math/shape_optimizer.py`): enumerates factorisations with padding/params/flops/peak costs. Genuine.
- **Activation-aware MPO**, covariance, iterative/randomized SVD: genuine but tightly coupled to `tensorcompact.core.types`.
- **Model surgeon, serialization, manifest/hashes, quantizer, benchmarks, healing/distillation, hardware detection**: substantive implementations with tests.
- **CLI**: declared in `pyproject.toml`; implementation exists (`cli.py`).
- **Test suite**: **289 passed in 139 s** on this host (Python 3.12, torch 2.15 CPU, transformers 5.27). No failures. 67 deprecation warnings originate in `scripts/generate_sbom.py` metadata access, not in library code.

### 1.2 Abliteration — what is real

- **Adapter discovery** (`modeling/adapter.py`): residual-stream writer discovery, attention/MLP output projections, fused MoE `[experts, hidden, input]`, tied-weight dedupe, rejection of quantized modules. Genuine.
- **Hooks** (`activation/hooks.py`): last-token and mean pooling, padding-aware, handles removed via `close()` / context manager. Genuine.
- **Direction estimation** (`direction/estimate.py`): difference-in-means per layer, ROC-AUC with tie handling, held-out split, Cohen's-d-like separation. Genuine.
- **Orthogonalisation** (`ablation/orthogonalize.py`): `W ← W − scale·r(rᵀW)`, 2-D and 3-D, norm modes, finite checks, no mutation of input. Genuine and numerically sound.
- **Apply / journal** (`ablation/apply.py`): in-place application on blueprint, dedupe of tied weights, refuses no-op. Genuine.
- **Evaluation** (`evaluation/refusal.py`, `capability.py`, `drift.py`, `verdict.py`): refusal classifier, capability probes, activation drift, accept/reject verdict. Genuine, heuristic refusal detection documented as such.
- **Pipeline / artifacts / report / reproducibility / CLI**: substantive.
- **Baseline test run (this host, Python 3.12, torch 2.15 CPU, transformers 5.27):**
  - `188 passed, 1 failed`. The failure is environmental: `test_load_local_model_roundtrip` requires `accelerate` for `device_map`, which is not installed in the shared venv. Not a logic defect in the repo.
- **No `trust_remote_code=True`** found in the loader; safetensors preferred; `.bin` rejected. Matches SPEC claims.

### 1.3 Paper (`LLMs Auto-mejorables Constantes.pdf`) — extracted architecture

The paper proposes **CS-CLM** (Constant-Size Continual Learning Model):

1. Read-only base weights `W_t`, versioned and hashed.
2. Ephemeral low-rank adapter `ΔΘ_fast` (LoRA/DoRA), reset after consolidation.
3. Bounded episodic buffer `B_ep` + immutable anchor buffer `B_anchor` (20–30% real data).
4. Deterministic external verifier `V` in a sandbox.
5. Consolidation gatekeeper with atomic rollback.
6. Wake/Sleep cycle: curriculum at the competence frontier (30–70% success), group sampling, external verification → episodic memory → adapter training with anchor replay + KL + EWC + OGD projection → trimmed (`DARE/TIES`-style) Fisher-damped merge → regression gate → promote or discard.
7. Theoretical limits acknowledged: finite information capacity, model collapse without external anchoring, reward hacking, silent capability degradation. The paper explicitly forbids unbounded self-training.

**Engineering consequence:** the paper is a *research programme*, not a finished algorithm. This product implements a measurable, bounded subset and marks the rest as research backlog. It never claims indefinite improvement.

---

## 2. BASELINE HEALTH

| Gate | TensorCompact | Abliteration | Notes |
| :--- | :--- | :--- | :--- |
| Source importable | yes | yes | with pinned deps |
| CLI entry point | declared + implemented | declared + implemented | not executed here |
| Unit tests | 289/289 pass | 188/189 on shared env | 1 env-only failure (missing `accelerate`) |
| Numerical tests | present (TT-SVD, gradients, quant) | present (directions, orthogonality) | reusable |
| Security tests | present (loader/path/schema) | present (regression) | reusable |
| Real-model coverage | limited (tiny HF fixtures) | limited (tiny fixtures) | no 7B assets available |
| GPU coverage | blocked (no CUDA host) | not applicable | stay `[B]`, never faked |

**Reproducibility caveat:** the source projects pin different torch ranges (2.9 vs 2.1) and different Python floors. They cannot be installed as-is into one environment without reconciliation. This is addressed in `DEPENDENCY_COMPATIBILITY.md`.

---

## 3. REUSABLE ASSETS AND RISKS

### 3.1 Reuse (adapted, not copy-pasted blindly)

| Asset | Decision |
| :--- | :--- |
| TT-SVD + tensorisation + error identity | Reimplemented in `compression/` with the same normative convention, decoupled from the source `types` module, and with independent numerical tests. |
| MPO contraction | Reimplemented as a self-contained `MPOLinear` with no import of the source package. |
| Shape search/cost model | Simplified but real enumeration in `compression/shape_search.py`. |
| Orthogonalisation | Reimplemented with support for a *direction subspace* (multiple directions via QR), preserving the residual-projection invariant. |
| Activation hooks / direction estimation | Reimplemented and generalised to arbitrary residual writers. |
| Adapter discovery | Reimplemented with the same architecture paths and MoE handling. |
| Manifest/hash discipline | Reimplemented as a Pydantic contract + SHA-256 streaming hashes. |
| Refusal classifier idea | Reimplemented as an explicitly heuristic signal, never the sole safety gate. |

### 3.2 Risks carried into the new product

- **Temporary dense reconstruction** during TT-SVD/merge can double peak RAM. Mitigated by chunked contracting, explicit peak accounting, and never reconstructing inside `forward`.
- **Performance regression**: MPO can reduce parameters but increase latency at low ranks. Every compression run records parameter count, artifact bytes, and measured forward latency; no speedup is claimed without measurement.
- **Quantized models**: in-place weight surgery on 4-bit tensors is invalid. The loader detects quantized modules and refuses ablation/compression unless a dequantized master is provided.
- **Fallback masking**: neither product may silently fall back to random directions or CPU when CUDA fails. Errors propagate; CPU fallback is explicit and logged.
- **Self-training collapse**: wake data only enters episodic memory after external verification; anchors are immutable and never model-generated.
- **Evaluation leakage**: calibration/regression anchors are hashed and excluded from training batches by hash.

---

## 4. PHASE 0 VERDICT

Both source repositories contain genuine, tested implementations worth integrating. The integration is **not** a copy: their packages, contracts, error types and configuration models are incompatible. The new monorepo therefore:

1. Reimplements the validated algorithms under one contract system.
2. Preserves the numerical invariants with independent tests.
3. Adds the missing product layers: unified registry, artifact manifests, quality gate, continual-learning lab, API and UI.
4. Keeps the original repositories untouched as provenance references.

**Baseline reproducible:** yes, with the caveat that the shared environment lacks `accelerate` for one Abliteration test and has no CUDA device. Both are recorded, not hidden.

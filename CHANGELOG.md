# CHANGELOG

## [0.1.0] — 2026-12-10

### Added

- Unified MURDOK MODEL FORGE monorepo.
- SQLite model registry with a strict lifecycle state machine.
- Safe model loader (safetensors only, `trust_remote_code=False`).
- Architecture inspection and residual-writer discovery, including fused MoE.
- Controlled ablation: activation hooks, direction estimation with held-out AUC,
  multi-direction orthogonalization and experimental profiles.
- Tensor compression: TT-SVD, MPO layers, tensorization search, sensitivity
  profiling, budgeted rank planning, surgeon, FP16/BF16/INT8 group quantization.
- Quality recovery by bounded distillation.
- Evaluation: perplexity, KL, capability probes, safety refusal signals, latency.
- Tri-state quality gate (`PASS`, `FAIL`, `INCONCLUSIVE`) with configurable thresholds.
- CS-CLM continual learning: bounded episodic memory, immutable anchors,
  external verifiers, in-house LoRA, Fisher/EWC, OGD, wake/sleep cycle,
  atomic consolidation and rollback.
- Immutable artifact store with Pydantic manifests, JSON Schema and SHA-256.
- Dense, MPO and INT8 artifact export; MPO loader reconstruction.
- FastAPI API with jobs, SSE streaming, optional local token, CSP/CORS and rate limiting.
- React 19 + TypeScript + Vite UI with ten modules and a pipeline editor.
- Typer CLI (`forge`).
- 130 automated tests across unit, numerical, integration, e2e and security.
- Academic README with Mermaid diagrams, formulas, mind map, 12-page comic gallery
  and an interactive audio player.

### Known limits

- No GPU validation on this host.
- No GGUF/AWQ/GPTQ exporter.
- No 1B+ benchmark evidence.
- MPO on random tiny weights is rejected by the gate, as expected.

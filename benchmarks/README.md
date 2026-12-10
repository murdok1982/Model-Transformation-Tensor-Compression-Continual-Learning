# BENCHMARKS

This directory stores benchmark protocols and **measured** results. It never
contains invented numbers or cross-machine comparisons presented as homogeneous.

## Protocol

1. Record host: CPU/GPU model, cores, RAM/VRAM, OS, torch/CUDA, dtype.
2. Warm up the model once; run at least three timed iterations; report median.
3. Keep the evaluation corpus, seed and tokenizer fixed.
4. Separate:
   - parameter count,
   - parameter bytes,
   - artifact bytes,
   - peak RAM,
   - peak VRAM,
   - forward latency,
   - tokens/s,
   - perplexity,
   - KL.
5. A parameter reduction is **not** a latency claim.
6. Mark unavailable metrics as `NOT_MEASURED`; do not fill them with estimates.
7. GPU and CPU results are reported in separate tables.

## Current evidence

| Item | Value | Status |
| :--- | ---: | :--- |
| Tiny Llama parameters | 41,120 | MEASURED |
| Dense artifact | ~171.9 KiB | MEASURED |
| Baseline perplexity | ~321–324 | MEASURED (demo corpus) |
| Forward latency | ~3.8–4.7 ms | MEASURED (CPU) |
| Streaming generation | ~280–370 tok/s | MEASURED (CPU) |
| MPO compression on random tiny weights | 51 % param plan / 74 % error | MEASURED and **REJECTED** by gate |
| 1B+ model compression | — | NOT_MEASURED |
| CUDA latency | — | BLOCKED (no GPU) |

## Files

- `configurations/` — machine-readable experiment configurations.
- `reports/` — generated reports (JSON/HTML) from real runs; never hand-written.
- `datasets/` — fixed corpora or hashes; no private data.

The demo can be reproduced with:

```bash
python examples/seed_demo.py --storage ./storage-demo
```

See `.factory/PERFORMANCE_TARGETS.md` for targets and `.factory/TECHNICAL_DEBT.md`
for the measurement gaps.

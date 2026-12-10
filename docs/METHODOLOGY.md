# METHODOLOGY

## 1. Spec-driven development

Every behaviour starts in `.factory/SPEC.md` with an ID (`REQ-XX`), an acceptance
criterion (`AC-XX`) and a verification anchor. Implementation follows the
contract, not the other way around. `.factory/TASKS.md` is the atomic backlog;
`.factory/ACCEPTANCE_MATRIX.md` records evidence.

## 2. Numerical first

Compression and ablation are numerical transformations. The project treats the
following as invariants, not suggestions:

- Tensorisation round-trip must be exact.
- TT-SVD error must satisfy `‖W−Ŵ‖² = Σ εₖ²`.
- MPO forward must match the dense reference within tolerance.
- Orthogonalisation must remove the projection.
- LoRA merge must equal `W + (α/r)BA`.
- OGD must zero the protected-subspace component.
- Perplexity and KL are checked against independent references.

A test that only checks “it ran” is not accepted for a numerical claim.

## 3. Measured vs estimated vs unavailable

`MetricValue` carries a status. The UI and the gate distinguish:

- `measured`: produced by an executed evaluation on this host.
- `estimated`: derived from a model or heuristic; never used as a benchmark.
- `not_available`: the metric was not produced.

A gate that lacks a required metric returns `INCONCLUSIVE`, not `PASS`.

## 4. Continual learning as a bounded experiment

The CS-CLM implementation follows the paper’s containment principles:

1. Base weights are frozen during wake.
2. Only externally verified experiences enter episodic memory.
3. Anchors are immutable and never model-generated.
4. An ephemeral low-rank adapter absorbs the update.
5. Fisher damping and OGD projection reduce interference.
6. The delta is trimmed and merged into a candidate copy.
7. A regression gate promotes or discards atomically.
8. Rollback restores a checkpoint with the same hash.

The project does **not** claim indefinite improvement. It measures how much
verified experience can be consolidated under fixed parameter and storage budgets.

## 5. Ablation safety

Abliteration is a controlled research transformation. The product:

- uses benign refuse/comply contrast prompts for direction estimation;
- never stores raw prompts in reports;
- measures capability and safety signals;
- rejects candidates that fail the gate;
- documents that a refusal classifier is heuristic, not a safety certificate.

## 6. Reproducibility

Every artifact records seed, hardware, dependency versions, hashes and the
quality gate. Every evaluation report records samples and status. The demo is
offline and does not depend on model downloads.

## 7. What would falsify a claim

| Claim | Falsification |
| :--- | :--- |
| TT-SVD error identity | Independent dense reconstruction differs beyond tolerance |
| MPO equivalence | Forward mismatch on fixed inputs |
| Gate blocks degradation | A failing candidate is promoted |
| Rollback restores | Hash differs after restore |
| No pickle | Any `.bin`/pickle path deserializes |
| Honest capability reporting | `not_available` shown as measured |

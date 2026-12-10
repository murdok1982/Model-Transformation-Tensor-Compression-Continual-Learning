# LICENSE ANALYSIS & THIRD-PARTY NOTICES

## 1. Inbound licenses

| Component | License | Obligations | Compatibility |
| :--- | :--- | :--- | :--- |
| TensorCompact-Engine | Apache-2.0 | Preserve NOTICE, license, patent grant, mark modifications | Compatible with outbound Apache-2.0 |
| Abliteration | MIT | Preserve copyright and permission notice | Compatible with Apache-2.0; MIT text retained |
| MURDOK MODEL FORGE | Apache-2.0 | Include LICENSE + NOTICE | — |

## 2. What was reused

This repository **does not import** the source packages at runtime. It
reimplements the published algorithms under new contracts. The following ideas
and mathematical constructions are attributed:

- TT-SVD sequential decomposition, rank policies and error accounting.
- Tensorisation index convention and padding/cropping.
- MPO contraction without dense materialisation.
- Shape search and cost scoring.
- Quantization error measurement.
- Residual-stream projection discovery and activation hooks.
- Difference-in-means direction estimation, ROC-AUC and orthogonalization.
- Refusal/capability evaluation concepts.

Because both source projects are authored by the same owner and are
license-compatible, the combined work can be distributed under Apache-2.0 while
preserving the MIT notice for the Abliteration-derived ideas.

## 3. Outbound license

`LICENSE` contains the full Apache License 2.0 text. `NOTICE` contains the
attribution and third-party notices.

## 4. Third-party dependencies

| Dependency | License | Notes |
| :--- | :--- | :--- |
| torch | BSD-3-Clause | Runtime |
| transformers | Apache-2.0 | Runtime |
| safetensors | Apache-2.0 | Runtime |
| numpy | BSD-3-Clause | Runtime |
| pydantic / pydantic-settings | MIT | Runtime |
| fastapi | MIT | Runtime |
| starlette / uvicorn | BSD-3-Clause | Runtime |
| typer / rich | MIT | Runtime |
| psutil | BSD-3-Clause | Runtime |
| PyYAML | MIT | Runtime |
| tokenizers | Apache-2.0 | Runtime |
| httpx | BSD-3-Clause | Runtime |
| python-multipart | Apache-2.0 | Runtime |
| React / React DOM / React Router | MIT | Frontend |
| Recharts | MIT | Frontend |
| Lucide | ISC | Frontend |
| Vite / TypeScript | MIT / Apache-2.0 | Build time |

An SBOM can be generated with `python scripts/generate_sbom.py` (optional).

## 5. Media

- Comic pages: owner-supplied work, included for documentation.
- Audio: owner-supplied work, included for documentation.
- Scientific PDFs: not redistributed in this repository; summarized with
  attribution in the README and `.factory/BASELINE_AUDIT.md`.

## 6. Distribution checklist

- [x] LICENSE included.
- [x] NOTICE included.
- [x] MIT text for Abliteration retained.
- [x] README documents provenance.
- [x] No GPL/AGPL dependency in the core runtime.
- [ ] Legal review for a public commercial release (out of scope for this delivery).

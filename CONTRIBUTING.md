# CONTRIBUTING

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cd apps/web && npm install && npm run build && cd ../..
```

## Non-negotiable gates

Every pull request must pass:

```bash
pytest -q
ruff check src tests examples
mypy src/murdok_model_forge
python scripts/validate_contracts.py
python scripts/check_forbidden_apis.py
cd apps/web && npm run build
```

## Rules

1. **Spec first.** A behaviour without a contract/AC is not ready to merge.
2. **No fake implementations.** No TODOs, stubs, mock data in production paths.
3. **No pickle.** Safetensors + JSON only.
4. **No silent fallbacks.** CUDA failure, missing metrics and incompatible
   architectures must fail loudly or return `NOT_AVAILABLE`.
5. **No invented metrics.** Distinguish measured, estimated and unavailable.
6. **No unsafe defaults.** `trust_remote_code=False`; CORS localhost; token optional.
7. **Tests are evidence.** A numerical change needs a numerical test.
8. **Preserve provenance.** Update `NOTICE` and `docs/LICENSES.md` if you reuse code.

## Adding a numerical algorithm

1. Add the contract to `.factory/SPEC.md` with an AC and a test path.
2. Implement in `src/murdok_model_forge/...`.
3. Add an independent numerical reference test.
4. Record assumptions and failure modes in the docstring.
5. Run the gates and update `.factory/ACCEPTANCE_MATRIX.md`.

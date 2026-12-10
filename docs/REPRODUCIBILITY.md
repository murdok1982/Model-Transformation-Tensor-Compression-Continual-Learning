# REPRODUCIBILITY

## Environment used for this delivery

| Item | Value |
| :--- | :--- |
| OS | Linux 7.1.5+kali-amd64 |
| CPU | x86_64, 4 physical / 8 logical cores |
| RAM | 15.4 GiB |
| GPU | none |
| Python | 3.12.16 |
| Torch | 2.15.0+cpu |
| Transformers | 5.27.0 |
| Node | 22.14.0 |
| npm | 10.9.2 |

The workspace filesystem is exFAT and does not support symlinks. The development
venv was placed in `/tmp/opencode/forge-venv`. On a normal filesystem, use a
project-local `.venv`.

## Full verification

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest -q
ruff check src tests examples
mypy src/murdok_model_forge
python scripts/validate_contracts.py
python scripts/check_forbidden_apis.py
python scripts/export_schemas.py

cd apps/web
npm install
npm run build
```

Expected evidence:

```text
130 passed
All checks passed!
Success: no issues found in 85 source files
CONTRACTS VALID
OK: no forbidden APIs in src/
```

## Offline demo

```bash
python examples/seed_demo.py --storage ./storage-demo
FORGE_STORAGE_ROOT=./storage-demo forge serve --port 8000
```

Open `http://127.0.0.1:8000`.

The demo builds a real 2-layer Llama and a BPE tokenizer locally. It does not
download models or datasets.

## Determinism

- Seeds are explicit in evaluation, wake, sleep and distillation.
- Tokenizer training in the demo is deterministic for a fixed corpus.
- Torch CPU kernels are deterministic for the tested operations; GPU determinism
  is not claimed.
- Hashes cover sorted file names and bytes.

## Artifacts

- Dense: standard HF `save_pretrained` directory.
- MPO: `config.json`, `model.safetensors` (non-MPO weights), `mpo_cores.safetensors`,
  `mpo_plan.json`, `forge_artifact.json`, tokenizer, `manifest.json`.
- INT8: `quantized.safetensors` + scales + `quantization.json`.

## No network in tests

The tests build their own tiny model and tokenizer. No Hugging Face Hub call is
required. Network model loading is opt-in and disabled by default.

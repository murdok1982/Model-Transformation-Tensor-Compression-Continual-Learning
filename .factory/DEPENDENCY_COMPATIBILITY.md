# DEPENDENCY & VERSION COMPATIBILITY

## 1. Source conflict analysis

| Component | TensorCompact | Abliteration | Conflict | Resolution |
| :--- | :--- | :--- | :--- | :--- |
| Python | `>=3.11,<3.13` | `>=3.10` | Floor differs | Monorepo targets `>=3.11,<3.13` |
| PyTorch | `>=2.9,<3.0` | `>=2.1` | Lower bound incompatible | Monorepo pins `>=2.6,<3.0` |
| Transformers | optional `>=4.57,<6` | `>=4.40,<6` | Compatible | `>=4.48,<6` |
| Accelerate | not required | `>=0.20` | Extra dependency | Not required; device placement handled explicitly |
| Pydantic | `>=2.9,<3` | absent | Only one project uses it | `>=2.9,<3` |
| Safetensors | `>=0.5.3` | `>=0.4` | Compatible | `>=0.5.3` |
| Typer/Rich | required | absent | CLI consolidation | Single `forge` CLI |
| NumPy | `>=1.26,<3` | implicit via torch | Compatible | `>=1.26,<3` |
| Packaging | hatchling | hatchling | Compatible | hatchling, `src/` layout |

## 2. Runtime matrix (this host)

| Item | Value |
| :--- | :--- |
| OS | Linux (exFAT external volume) |
| CPU | host CPU, 15 GiB RAM (≈11 GiB available) |
| GPU | none (`nvidia-smi` absent) |
| Python | 3.12.16 |
| Torch | 2.15.0+cpu |
| Transformers | 5.27.0 |
| NumPy | 2.x |
| FastAPI | 0.166 |
| Node | 22.14.0 |

### 2.1 Filesystem constraint

The workspace lives on **exFAT**, which does not support symlinks. Consequences:

- Python virtual environments cannot be created inside the workspace; the development venv lives in `/tmp/opencode/forge-venv` (approved temp area).
- `npm install` may fail creating `.bin` symlinks inside the workspace; the frontend is therefore built with a temporary `node_modules` located outside the repository and its output is copied to `apps/web/dist`.
- This is an environment constraint, not a product dependency. The documented setup works normally on ext4/APFS/NTFS.

## 3. Dependency policy

1. **One lockfile** (`uv.lock`) when generated; CI uses `uv sync --frozen`.
2. **Optional extras only** for GPU/quantization. Core install must run on CPU.
3. **No cloud dependency** is required. No telemetry, no remote model download at runtime unless the user explicitly imports a Hugging Face id and permits network.
4. **Banned APIs:** `pickle`, `dill`, `marshal` (Ruff banned-api). Safetensors + JSON only.
5. **Transformers** is a core dependency because model loading, architecture detection and generation are core product capabilities. It is pinned to a broad compatible range and exercised by tests on the installed version.
6. **GGUF** has no validated exporter in this release; it is reported as `NOT_AVAILABLE`, never silently accepted.
7. **bitsandbytes** is an optional extra (`quant`); its absence does not break core functionality.

## 4. Known version risks

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| Transformers 5.x API drift (`from_pretrained`, tokenizer) | Loader/export may need guards | Loader isolated in `models/loader.py`; tests run against installed 5.27 |
| Torch 2.15 CPU wheel only | No GPU validation | GPU remains `BLOCKED (hardware)` in acceptance matrix |
| exFAT + symlinks | venv/node_modules placement | Documents external build directories; no code impact |
| SafeTensors custom modules (MPO) | HF `save_pretrained` cannot serialize `MPOLinear` | Custom artifact writer: HF dense weights + `mpo_cores.safetensors` + plan JSON; loader rebuilds |
| Tokenizer availability offline | E2E tests could require network | Tests build a local byte-level tokenizer and tiny model; no internet required |

## 5. Reproducible install (CPU)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

With `uv`:

```bash
uv sync --extra dev --frozen   # when uv.lock is present
```

The README documents the exact commands actually executed in this delivery.

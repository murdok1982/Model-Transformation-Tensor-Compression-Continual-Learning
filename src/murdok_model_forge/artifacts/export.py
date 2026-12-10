"""Artifact export and reload.

Two representations are supported:

* ``dense`` — standard Hugging Face ``save_pretrained`` directory;
* ``mpo`` — custom directory with dense non-MPO weights plus MPO cores and a
  plan. HF cannot serialise custom modules, so the loader rebuilds them.

INT8 is an artifact-level storage format (int8 values + scales). The live model
is not mutated in place.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from ..compression.mpo import MPOLinear
from ..compression.surgeon import _set_module, convert_mpo_to_dense
from ..compression.tensorize import TensorShape
from ..core.errors import IntegrityError, ModelLoadError, NotAvailableError
from ..core.hashing import sha256_model_dir
from ..core.paths import atomic_write_json, atomic_write_text
from ..models.inspection import architecture_name, count_parameters
from ..models.loader import LoadedModel
from ..models.tokenizer import ByteTokenizer


def _tokenizer_save(tokenizer: Any, path: Path) -> None:
    if isinstance(tokenizer, ByteTokenizer):
        atomic_write_json(
            path / "forge_tokenizer.json",
            {"kind": "byte", "vocab_size": tokenizer.vocab_size, "offset": 4},
        )
        return
    tokenizer.save_pretrained(path)


def _tokenizer_load(path: Path) -> Any:
    marker = path / "forge_tokenizer.json"
    if marker.exists():
        return ByteTokenizer()
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path), trust_remote_code=False, local_files_only=True)


def save_dense_model(model: nn.Module, tokenizer: Any, path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    candidate: nn.Module = copy.deepcopy(model)
    candidate.to(device="cpu")
    convert_mpo_to_dense(candidate)
    cast(Any, candidate).save_pretrained(str(path), safe_serialization=True)
    _tokenizer_save(tokenizer, path)
    return path


def save_mpo_artifact(model: nn.Module, tokenizer: Any, path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    config = getattr(model, "config", None)
    if config is None:
        raise ModelLoadError("Cannot export an MPO artifact without a model config.")
    config.save_pretrained(path)
    _tokenizer_save(tokenizer, path)
    state = model.state_dict()
    mpo_modules = {
        name: module for name, module in model.named_modules() if isinstance(module, MPOLinear)
    }
    if not mpo_modules:
        raise ModelLoadError("No MPO layers found; use dense export instead.")

    mpo_prefixes = tuple(f"{name}.cores." for name in mpo_modules)
    base_state: dict[str, torch.Tensor] = {}
    cores_state: dict[str, torch.Tensor] = {}
    plan: list[dict[str, Any]] = []
    for key, tensor in state.items():
        if key.startswith(mpo_prefixes):
            continue
        base_state[key] = tensor.detach().cpu().contiguous()
    for name, module in mpo_modules.items():
        core_keys = []
        for index, core in enumerate(module.cores):
            key = f"{name}.core.{index}"
            cores_state[key] = core.detach().cpu().contiguous()
            core_keys.append(key)
        plan.append(
            {
                "name": name,
                "shape": module.shape.to_dict(),
                "cores": core_keys,
                "bias": f"{name}.bias" if module.bias is not None else None,
                "metadata": module.metadata,
            }
        )
    save_file(base_state, str(path / "model.safetensors"))
    save_file(cores_state, str(path / "mpo_cores.safetensors"))
    atomic_write_json(
        path / "mpo_plan.json",
        {"format": "murdok-mpo-v1", "modules": plan, "core_count": len(cores_state)},
    )
    atomic_write_json(
        path / "forge_artifact.json",
        {
            "format": "murdok-forge-v1",
            "representation": "mpo",
            "base_state": "model.safetensors",
            "cores": "mpo_cores.safetensors",
            "plan": "mpo_plan.json",
        },
    )
    return path


def save_quantized_int8_artifact(
    model: nn.Module,
    tokenizer: Any,
    path: Path,
    *,
    group_size: int = 64,
    min_elements: int = 1024,
) -> Path:
    from ..compression.quantization import quantize_state_dict_groupwise

    path.mkdir(parents=True, exist_ok=True)
    config = getattr(model, "config", None)
    if config is None:
        raise ModelLoadError("Cannot export a quantized artifact without a model config.")
    config.save_pretrained(path)
    _tokenizer_save(tokenizer, path)
    state = model.state_dict()
    quantized, errors = quantize_state_dict_groupwise(
        state, group_size=group_size, min_elements=min_elements
    )
    if not quantized:
        raise NotAvailableError(
            "No tensors met the INT8 quantization threshold.",
            hint="The model is too small for meaningful group-wise quantization.",
        )
    payload: dict[str, torch.Tensor] = {}
    metadata: dict[str, Any] = {
        "format": "murdok-int8-v1",
        "group_size": group_size,
        "tensors": {},
        "errors": [error.to_dict() for error in errors],
    }
    base_state: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if name in quantized:
            q = quantized[name]
            payload[f"{name}.q"] = q.values.contiguous()
            payload[f"{name}.scale"] = q.scales.contiguous()
            metadata["tensors"][name] = {
                "shape": list(q.shape),
                "group_size": q.group_size,
                "original_dtype": str(q.original_dtype).replace("torch.", ""),
            }
        else:
            base_state[name] = tensor.detach().cpu().contiguous()
    save_file(payload, str(path / "quantized.safetensors"))
    save_file(base_state, str(path / "model.safetensors"))
    atomic_write_json(path / "quantization.json", metadata)
    atomic_write_json(
        path / "forge_artifact.json",
        {
            "format": "murdok-forge-v1",
            "representation": "quantized",
            "base_state": "model.safetensors",
            "quantized": "quantized.safetensors",
            "quantization": "quantization.json",
        },
    )
    return path


def load_forge_artifact(
    path: Path,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> LoadedModel:
    from transformers import AutoConfig, AutoModelForCausalLM

    marker_path = path / "forge_artifact.json"
    if not marker_path.exists():
        from ..models.loader import load_model

        return load_model(path, device_mode="CPU_ONLY", dtype_name="float32")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    representation = marker.get("representation")
    config = AutoConfig.from_pretrained(str(path), trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_config(config)
    base_state = load_file(str(path / marker["base_state"]))
    missing, _unexpected = model.load_state_dict(base_state, strict=False)

    if representation == "mpo":
        plan = json.loads((path / marker["plan"]).read_text(encoding="utf-8"))
        cores = load_file(str(path / marker["cores"]))
        for entry in plan["modules"]:
            module_name = entry["name"]
            shape = TensorShape.from_dict(entry["shape"])
            core_tensors = [cores[key] for key in entry["cores"]]
            existing = dict(model.named_modules()).get(module_name)
            bias = None
            if isinstance(existing, nn.Linear) and existing.bias is not None:
                bias = existing.bias.detach().clone()
            layer = MPOLinear(core_tensors, shape, bias=bias, metadata=entry.get("metadata") or {})
            _set_module(model, module_name, layer)
    elif representation == "quantized":
        quantized = load_file(str(path / marker["quantized"]))
        metadata = json.loads((path / marker["quantization"]).read_text(encoding="utf-8"))
        dequantized: dict[str, torch.Tensor] = {}
        for name, info in metadata["tensors"].items():
            values = quantized[f"{name}.q"].to(torch.float32)
            scales = quantized[f"{name}.scale"].to(torch.float32)
            group = int(info["group_size"])
            repeated = scales.repeat_interleave(group)[: values.numel()]
            restored = (values.reshape(-1) * repeated).reshape(tuple(info["shape"]))
            dequantized[name] = restored.to(getattr(torch, info["original_dtype"]))
        model.load_state_dict(dequantized, strict=False)
    elif representation != "dense":
        raise IntegrityError(f"Unknown artifact representation: {representation}")

    tokenizer = _tokenizer_load(path)
    target_dtype = dtype or torch.float32
    model = model.to(dtype=target_dtype)
    target_device = device or torch.device("cpu")
    model.to(target_device)
    model.eval()
    architecture = architecture_name(config, model)
    parameters = count_parameters(model)
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        path=path,
        architecture=architecture,
        dtype=target_dtype,
        device=target_device,
        config=config,
        parameters=parameters,
        weight_bytes=artifact_bytes(path),
        sha256=sha256_model_dir(path),
        quantized=representation == "quantized",
        warnings=(
            [f"Missing keys on load: {len(missing)}"]
            if missing and representation == "mpo"
            else []
        ),
    )


def artifact_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def copy_artifact(source: Path, destination: Path) -> Path:
    if destination.exists():
        raise IntegrityError("Destination artifact already exists; versions are immutable.")
    shutil.copytree(source, destination)
    return destination


def write_manifest_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


__all__ = [
    "artifact_bytes",
    "copy_artifact",
    "load_forge_artifact",
    "save_dense_model",
    "save_mpo_artifact",
    "save_quantized_int8_artifact",
    "write_manifest_json",
]

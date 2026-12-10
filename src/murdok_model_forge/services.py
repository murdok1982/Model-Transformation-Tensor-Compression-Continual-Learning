"""Application services: one lifecycle shared by CLI, API and UI."""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import torch

from .ablation.pipeline import AblationAnalysis, analyze, apply_to_candidate, measure_weight_drift
from .ablation.profiles import get_profile
from .ablation.prompts import default_prompt_pairs, split_pairs
from .artifacts.export import (
    artifact_bytes,
    copy_artifact,
    load_forge_artifact,
    save_dense_model,
    save_mpo_artifact,
    save_quantized_int8_artifact,
)
from .artifacts.manifests import build_manifest, write_manifest
from .artifacts.store import ArtifactStore
from .compression.mpo import MPOLinear
from .compression.quantization import quantize_model_inplace, unsupported_format
from .compression.rank_planner import RankPlan, plan_ranks
from .compression.sensitivity import normalise_scores, profile_model
from .compression.strategies import get_strategy, list_strategies
from .compression.surgeon import compress_model
from .continual.anchors import AnchorStore
from .continual.episodic import EpisodicMemory
from .continual.fisher import (
    fisher_diagonal,
    fisher_summary,
    load_fisher,
    save_fisher,
)
from .continual.ogd import activation_basis
from .continual.sleep import (
    SleepConfig,
    build_safe_candidate,
    train_adapter,
)
from .continual.verifier import VerifierRegistry, default_arithmetic_curriculum
from .continual.wake import WakeConfig, run_wake
from .core.audit import AuditLog
from .core.config import ForgeSettings, StoragePaths, default_settings
from .core.contracts import (
    ArtifactManifest,
    CheckpointRecord,
    EvaluationReport,
    GateReport,
    GateStatus,
    MemorySource,
    ModelRecord,
    ModelState,
    Operation,
    TransformationRecord,
)
from .core.errors import (
    ConflictError,
    GateError,
    IntegrityError,
    ModelLoadError,
    NotFoundError,
    ValidationError,
)
from .core.events import EventBus, JobManager
from .core.hashing import sha256_artifact_dir, sha256_model_dir
from .evaluation.runner import EvaluationConfig, compare, evaluate_model
from .hardware.detection import HardwareProfile, detect_hardware
from .inference.engine import GenerationResult, generate
from .models.inspection import count_parameters, model_summary
from .models.loader import LoadedModel, load_model, require_transformable
from .models.registry import ModelRegistry
from .recovery.distillation import DistillationConfig, distill

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

_COMPRESSIBLE_SUFFIXES = ("o_proj", "out_proj", "down_proj", "c_proj", "dense", "w2")


def _device_mode(settings: ForgeSettings) -> str:
    return {"auto": "AUTO", "cpu": "CPU_ONLY", "cuda": "GPU"}[settings.device]


class ForgeContext:
    """Shared dependencies. One context per process."""

    def __init__(self, settings: ForgeSettings | None = None) -> None:
        self.settings = settings or default_settings()
        self.paths = StoragePaths.build(self.settings.storage_root)
        self.registry = ModelRegistry(self.paths.db)
        self.memory = EpisodicMemory(self.paths.db, capacity=500)
        self.anchors = AnchorStore(self.paths.memory)
        self.artifacts = ArtifactStore(self.paths.exports)
        self.audit = AuditLog(self.paths.audit)
        self.hardware: HardwareProfile = detect_hardware()
        self.events = EventBus()
        self.jobs = JobManager(workers=self.settings.job_workers, events=self.events)

    def shutdown(self) -> None:
        self.jobs.shutdown()


class ForgeService:
    """High-level operations used by the API and CLI."""

    def __init__(self, context: ForgeContext) -> None:
        self.ctx = context
        self.settings = context.settings
        self.paths = context.paths
        self.registry = context.registry
        self.memory = context.memory
        self.anchors = context.anchors
        self.audit = context.audit

    # ------------------------------------------------------------------ models
    def import_model(
        self,
        reference: str,
        *,
        name: str | None = None,
        copy_files: bool = True,
    ) -> ModelRecord:
        source = self._resolve_model_reference(reference)
        from .core.hashing import weight_files

        weight_bytes = sum(item.stat().st_size for item in weight_files(source))
        if weight_bytes > self.settings.max_model_bytes:
            raise ModelLoadError(
                "Model exceeds the configured size limit before import.",
                context={"weight_bytes": weight_bytes, "limit": self.settings.max_model_bytes},
            )
        model_id = f"mdl_{uuid.uuid4().hex[:16]}"
        destination = self.paths.model_dir(model_id)
        if copy_files:
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copytree(source, destination)
            except FileExistsError as exc:
                raise ConflictError("Model directory already exists.") from exc
            load_path = destination
        else:
            load_path = source

        loaded = load_model(
            load_path,
            device_mode="CPU_ONLY",
            dtype_name=self.settings.dtype,
            local_files_only=True,
            allow_network=self.settings.allow_network,
            hardware=self.ctx.hardware,
            max_bytes=self.settings.max_model_bytes,
        )
        digest = sha256_model_dir(load_path)
        existing = self.registry.find_by_hash(digest)
        if existing is not None and existing.source == str(source):
            if copy_files and destination.exists():
                shutil.rmtree(destination, ignore_errors=True)
            return existing

        record = ModelRecord(
            model_id=model_id,
            name=name or source.name,
            architecture=loaded.architecture,
            source=str(source),
            tokenizer=loaded.tokenizer_name,
            dtype=str(loaded.dtype).replace("torch.", ""),
            parameters=loaded.parameters,
            artifact_bytes=artifact_bytes(load_path),
            sha256=digest,
            license=self._read_license(load_path),
            state=ModelState.IMPORTED,
            config={
                "parameters_before": loaded.parameters,
                "model_summary": model_summary(loaded),
                "copied": copy_files,
                "imported_from": str(source),
            },
            hardware={"device": str(loaded.device), "cpu": self.ctx.hardware.cpu},
        )
        self.registry.register(record)
        self.registry.transition(model_id, ModelState.INSPECTED, note="imported and inspected")
        self.registry.add_checkpoint(
            CheckpointRecord(
                model_id=model_id,
                path=str(load_path),
                sha256=digest,
                kind="base",
                metadata={"operation": "import"},
            )
        )
        self.audit.record(
            "model.import",
            subject=model_id,
            outcome="ok",
            detail={"architecture": loaded.architecture},
        )
        return self.registry.get(model_id)

    def _resolve_model_reference(self, reference: str) -> Path:
        raw = Path(reference).expanduser()
        if raw.exists():
            resolved = raw.resolve()
            if not resolved.is_dir():
                raise ValidationError("Model reference must be a directory.")
            return resolved
        if not self.settings.allow_network:
            raise NotFoundError(
                "Local model directory not found.",
                hint="Provide a local safetensors checkpoint or enable network access explicitly.",
            )
        raise ValidationError(
            "Remote model ids require an explicit download step, not implemented in this release.",
            hint="Download the checkpoint locally, then import the directory.",
        )

    @staticmethod
    def _read_license(path: Path) -> str:
        config_path = path / "config.json"
        if config_path.exists():
            try:
                payload = json.loads(config_path.read_text(encoding="utf-8"))
                if isinstance(payload.get("license"), str):
                    return payload["license"]
            except json.JSONDecodeError:
                pass
        for name in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
            candidate = path / name
            if candidate.exists():
                first = candidate.read_text(encoding="utf-8", errors="replace").splitlines()[:3]
                return " ".join(first)[:120]
        return "unspecified"

    def list_models(self) -> list[ModelRecord]:
        return self.registry.list_models()

    def get_model(self, model_id: str) -> ModelRecord:
        return self.registry.get(model_id)

    def delete_model(self, model_id: str, *, confirm: bool = False) -> None:
        if not confirm:
            raise ConflictError("Model deletion requires explicit confirmation.")
        record = self.registry.get(model_id)
        self.registry.delete(model_id, force=True)
        directory = self.paths.model_dir(model_id)
        if directory.exists() and str(directory) != record.source:
            shutil.rmtree(directory, ignore_errors=True)
        self.audit.record("model.delete", subject=model_id, outcome="ok")

    def load_record(self, record: ModelRecord) -> LoadedModel:
        directory = self.paths.model_dir(record.model_id)
        path = directory if directory.exists() else Path(record.source)
        if not path.exists():
            raise ModelLoadError("Model files are no longer available.")
        if (path / "forge_artifact.json").exists():
            loaded = load_forge_artifact(
                path,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            loaded.sha256 = record.sha256
            return loaded
        loaded = load_model(
            path,
            device_mode=_device_mode(self.settings),
            dtype_name=self.settings.dtype,
            local_files_only=True,
            allow_network=False,
            hardware=self.ctx.hardware,
            max_bytes=self.settings.max_model_bytes,
        )
        return loaded

    def inspect(self, model_id: str) -> dict[str, Any]:
        record = self.registry.get(model_id)
        loaded = self.load_record(record)
        summary = model_summary(loaded)
        summary["state"] = record.state.value
        summary["sha256"] = record.sha256
        summary["linear_layers_detail"] = self._linear_inventory(loaded)
        return summary

    @staticmethod
    def _linear_inventory(loaded: LoadedModel) -> list[dict[str, Any]]:
        from .models.inspection import linear_inventory

        return linear_inventory(loaded.model)[:400]

    # -------------------------------------------------------------- evaluation
    def _eval_config(self, *, quick: bool = True) -> EvaluationConfig:
        if quick:
            return EvaluationConfig(
                suites=("perplexity", "capability", "safety"),
                calibration_texts=EvaluationConfig().calibration_texts[:4],
                max_length=64,
                max_new_tokens=6,
                capability_domains=("mathematics", "instruction_following"),
                latency_repeats=2,
            )
        return EvaluationConfig()

    def evaluate_model(
        self,
        model_id: str,
        *,
        config: EvaluationConfig | None = None,
        reference_id: str | None = None,
    ) -> EvaluationReport:
        record = self.registry.get(model_id)
        loaded = self.load_record(record)
        reference = None
        if reference_id:
            reference = self.load_record(self.registry.get(reference_id)).model
        report = evaluate_model(
            model_id,
            loaded.model,
            loaded.tokenizer,
            config or self._eval_config(quick=False),
            reference=reference,
        )
        self.registry.add_evaluation(report)
        self.registry.update_metrics(
            model_id, {name: metric.model_dump(mode="json") for name, metric in report.metrics.items()}
        )
        if report.gate is not None and report.gate.status is GateStatus.PASS:
            self.audit.record("evaluation.gate", subject=model_id, outcome="pass")
            if record.state is ModelState.INSPECTED:
                # Best-effort: a concurrent evaluation may have advanced the state.
                with contextlib.suppress(Exception):
                    self.registry.transition(
                        model_id, ModelState.BASELINE_VALIDATED, note="baseline gate pass"
                    )
                    self.registry.mark_validated(model_id)
            elif record.state in (ModelState.ABLITERATED, ModelState.COMPRESSED, ModelState.RECOVERED):
                with contextlib.suppress(Exception):
                    self.registry.transition(model_id, ModelState.VALIDATED, note="quality gate pass")
        return report

    def _baseline(self, loaded: LoadedModel) -> EvaluationReport:
        return evaluate_model(
            "baseline",
            loaded.model,
            loaded.tokenizer,
            self._eval_config(quick=True),
        )

    # ------------------------------------------------------------------ ablation
    def analyze_ablation(
        self,
        model_id: str,
        *,
        profile: str = "BALANCED",
        overrides: dict[str, Any] | None = None,
        positive_prompts: list[str] | None = None,
        negative_prompts: list[str] | None = None,
    ) -> tuple[AblationAnalysis, ModelRecord, LoadedModel]:
        record = self.registry.get(model_id)
        loaded = self.load_record(record)
        require_transformable(loaded)
        ablation_profile = get_profile(profile, overrides)
        if positive_prompts and negative_prompts:
            positives, negatives = positive_prompts, negative_prompts
        else:
            positives, negatives, _ = split_pairs(default_prompt_pairs())
        analysis = analyze(
            loaded,
            positives,
            negatives,
            ablation_profile,
            max_length=96,
            batch_size=2,
        )
        return analysis, record, loaded

    def run_ablation(
        self,
        model_id: str,
        *,
        profile: str = "BALANCED",
        overrides: dict[str, Any] | None = None,
        positive_prompts: list[str] | None = None,
        negative_prompts: list[str] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        analysis, record, loaded = self.analyze_ablation(
            model_id,
            profile=profile,
            overrides=overrides,
            positive_prompts=positive_prompts,
            negative_prompts=negative_prompts,
        )
        baseline = self._baseline(loaded)
        candidate_model, outcome = apply_to_candidate(loaded, analysis)
        candidate_report = evaluate_model(
            "candidate",
            candidate_model,
            loaded.tokenizer,
            self._eval_config(quick=True),
            reference=loaded.model,
        )
        gate = compare(baseline, candidate_report, thresholds=self.settings.thresholds).gate
        drift = measure_weight_drift(loaded.model, candidate_model)
        run_id = f"abl_{uuid.uuid4().hex[:12]}"
        report_payload = {
            "run_id": run_id,
            "model_id": model_id,
            "profile": analysis.plan.profile.model_dump(),
            "analysis": analysis.to_public(),
            "outcome": outcome.to_dict(),
            "weight_drift": drift,
            "baseline": baseline.model_dump(mode="json"),
            "candidate": candidate_report.model_dump(mode="json"),
            "gate": gate.model_dump(mode="json") if gate else None,
            "elapsed_s": time.perf_counter() - started,
            "prompts_persisted": False,
        }
        run_dir = self.paths.runs / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.json").write_text(
            json.dumps(report_payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        if gate is not None and gate.status is GateStatus.PASS:
            new_record = self._persist_candidate(
                parent=record,
                model=candidate_model,
                tokenizer=loaded.tokenizer,
                operation=Operation.ABLATION,
                state=ModelState.ABLITERATED,
                gate=gate,
                evaluation=candidate_report,
                representation="dense",
                transformation=analysis.plan.to_dict(),
                bytes_before=record.artifact_bytes,
                parameters_before=record.parameters,
            )
            self.registry.add_transformation(
                TransformationRecord(
                    model_id=new_record.model_id,
                    parent_model_id=model_id,
                    operation=Operation.ABLATION,
                    config=analysis.plan.profile.model_dump(),
                    result={"gate": gate.model_dump(mode="json"), "run_id": run_id},
                )
            )
            self.audit.record("ablation.promote", subject=new_record.model_id, outcome="pass")
            return {
                "run_id": run_id,
                "accepted": True,
                "candidate": new_record.model_dump(mode="json"),
                "gate": gate.model_dump(mode="json"),
                "outcome": outcome.to_dict(),
                "analysis": analysis.to_public(),
                "baseline_metrics": {k: v.model_dump(mode="json") for k, v in baseline.metrics.items()},
                "candidate_metrics": {
                    k: v.model_dump(mode="json") for k, v in candidate_report.metrics.items()
                },
                "weight_drift": drift,
            }
        self.registry.add_transformation(
            TransformationRecord(
                model_id=model_id,
                operation=Operation.ABLATION,
                config=analysis.plan.profile.model_dump(),
                result={
                    "gate": gate.model_dump(mode="json") if gate else None,
                    "outcome": outcome.to_dict(),
                    "run_id": run_id,
                    "discarded": True,
                },
            )
        )
        self.audit.record("ablation.discard", subject=model_id, outcome="rejected")
        return {
            "run_id": run_id,
            "accepted": False,
            "candidate": None,
            "gate": gate.model_dump(mode="json") if gate else None,
            "outcome": outcome.to_dict(),
            "analysis": analysis.to_public(),
            "baseline_metrics": {k: v.model_dump(mode="json") for k, v in baseline.metrics.items()},
            "candidate_metrics": {
                k: v.model_dump(mode="json") for k, v in candidate_report.metrics.items()
            },
            "weight_drift": drift,
        }

    # ----------------------------------------------------------------- compression
    def compression_sensitivity(self, model_id: str) -> dict[str, Any]:
        record = self.registry.get(model_id)
        loaded = self.load_record(record)
        names = self._compressible_names(loaded.model)
        entries = normalise_scores(profile_model(loaded.model, include=set(names)))
        return {
            "model_id": model_id,
            "layers": [entry.to_dict() for entry in entries],
            "selected": len(entries),
            "linear_total": sum(1 for _ in loaded.model.modules() if isinstance(_, torch.nn.Linear)),
        }

    @staticmethod
    def _compressible_names(model: torch.nn.Module) -> set[str]:
        names: set[str] = set()
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            leaf = name.split(".")[-1]
            if leaf in _COMPRESSIBLE_SUFFIXES and ("layers" in name or ".h." in name or "blocks" in name):
                names.add(name)
        if not names:
            for name, module in model.named_modules():
                if (
                    isinstance(module, torch.nn.Linear)
                    and min(module.in_features, module.out_features) >= 16
                    and not name.endswith("lm_head")
                ):
                    names.add(name)
        return names

    def compression_plan(
        self,
        model_id: str,
        *,
        strategy: str = "BALANCED",
        target_reduction: float | None = None,
        parameter_budget: int | None = None,
        max_rank: int | None = None,
        order: int | None = None,
    ) -> dict[str, Any]:
        record = self.registry.get(model_id)
        loaded = self.load_record(record)
        preset = get_strategy(strategy)
        names = self._compressible_names(loaded.model)
        entries = normalise_scores(profile_model(loaded.model, include=set(names)))
        if not entries:
            raise ValidationError("No compressible linear layers were found.")
        rank_plan = plan_ranks(
            entries,
            budget=parameter_budget,
            max_rank=max_rank or preset.max_rank,
            min_rank=preset.min_rank,
            order=order or preset.order,
            target_reduction=target_reduction if target_reduction is not None else preset.target_reduction,
        )
        return {
            "model_id": model_id,
            "strategy": preset.name,
            "sensitivity": [entry.to_dict() for entry in entries],
            "plan": rank_plan.to_dict(),
        }

    def run_compression(
        self,
        model_id: str,
        *,
        strategy: str = "BALANCED",
        target_reduction: float | None = None,
        parameter_budget: int | None = None,
        max_rank: int | None = None,
        order: int | None = None,
        quantization: str = "none",
        persist: bool = True,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        record = self.registry.get(model_id)
        reference = self.load_record(record)
        require_transformable(reference)
        plan_payload = self.compression_plan(
            model_id,
            strategy=strategy,
            target_reduction=target_reduction,
            parameter_budget=parameter_budget,
            max_rank=max_rank,
            order=order,
        )
        plan = self._plan_from_payload(plan_payload["plan"])
        candidate = self.load_record(record)
        surgery = compress_model(candidate.model, plan)
        if not surgery.replaced:
            raise ValidationError("No layer was compressed; check the plan and shapes.")
        if quantization != "none" and quantization not in ("fp16", "bf16"):
            if quantization == "int8":
                raise ValidationError(
                    "INT8 is artifact-level only; run it at export time.",
                    hint="Use quantization=int8 with artifact export.",
                )
            unsupported_format(quantization)
        if quantization in ("fp16", "bf16"):
            quantize_model_inplace(candidate.model, quantization)  # type: ignore[arg-type]
        baseline = self._baseline(reference)
        candidate_report = evaluate_model(
            "candidate",
            candidate.model,
            candidate.tokenizer,
            self._eval_config(quick=True),
            reference=reference.model,
        )
        gate = compare(baseline, candidate_report, thresholds=self.settings.thresholds).gate
        before_latency = baseline.metrics.get("latency_ms")
        after_latency = candidate_report.metrics.get("latency_ms")
        metrics = {
            "parameters_before": surgery.parameters_before,
            "parameters_after": surgery.parameters_after,
            "parameter_reduction": surgery.reduction,
            "artifact_bytes_before": record.artifact_bytes,
            "latency_before_ms": before_latency.value if before_latency else None,
            "latency_after_ms": after_latency.value if after_latency else None,
            "relative_error_mean": (
                sum(item["relative_error"] for item in surgery.replaced) / len(surgery.replaced)
            ),
        }
        run_id = f"cmp_{uuid.uuid4().hex[:12]}"
        result: dict[str, Any] = {
            "run_id": run_id,
            "model_id": model_id,
            "strategy": plan_payload["strategy"],
            "plan": plan_payload["plan"],
            "surgery": surgery.to_dict(),
            "metrics": metrics,
            "qantization": quantization,
            "baseline_metrics": {k: v.model_dump(mode="json") for k, v in baseline.metrics.items()},
            "candidate_metrics": {
                k: v.model_dump(mode="json") for k, v in candidate_report.metrics.items()
            },
            "gate": gate.model_dump(mode="json") if gate else None,
            "accepted": bool(gate and gate.status is GateStatus.PASS),
            "candidate": None,
            "elapsed_s": time.perf_counter() - started,
        }
        if gate is not None and gate.status is GateStatus.PASS and persist:
            representation = "mpo"
            new_record = self._persist_candidate(
                parent=record,
                model=candidate.model,
                tokenizer=candidate.tokenizer,
                operation=Operation.COMPRESSION,
                state=ModelState.COMPRESSED,
                gate=gate,
                evaluation=candidate_report,
                representation=representation,
                transformation=plan_payload["plan"],
                bytes_before=record.artifact_bytes,
                parameters_before=record.parameters,
            )
            result["candidate"] = new_record.model_dump(mode="json")
            result["metrics"]["artifact_bytes_after"] = new_record.artifact_bytes
            result["metrics"]["artifact_ratio"] = (
                record.artifact_bytes / new_record.artifact_bytes
                if new_record.artifact_bytes
                else 0.0
            )
            self.registry.add_transformation(
                TransformationRecord(
                    model_id=new_record.model_id,
                    parent_model_id=model_id,
                    operation=Operation.COMPRESSION,
                    config={"strategy": plan_payload["strategy"], "quantization": quantization},
                    result={"metrics": metrics, "gate": gate.model_dump(mode="json")},
                )
            )
        else:
            self.registry.add_transformation(
                TransformationRecord(
                    model_id=model_id,
                    operation=Operation.COMPRESSION,
                    config={"strategy": plan_payload["strategy"], "quantization": quantization},
                    result={"metrics": metrics, "gate": gate.model_dump(mode="json") if gate else None},
                )
            )
        run_dir = self.paths.runs / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
        )
        self.audit.record(
            "compression.run",
            subject=model_id,
            outcome="pass" if result["accepted"] else "rejected",
            detail={"strategy": strategy, "replaced": len(surgery.replaced)},
        )
        return result

    @staticmethod
    def _plan_from_payload(payload: dict[str, Any]) -> RankPlan:
        entries = []
        from .compression.rank_planner import LayerPlan

        for item in payload["layers"]:
            entries.append(
                LayerPlan(
                    name=str(item["name"]),
                    out_features=int(item["out_features"]),
                    in_features=int(item["in_features"]),
                    order=int(item["order"]),
                    sensitivity=float(item["sensitivity"]),
                    rank=int(item["rank"]),
                    params=int(item["params"]),
                    dense_params=int(item["dense_params"]),
                )
            )
        return RankPlan(
            entries=tuple(entries),
            budget=int(payload["budget"]),
            total_params=int(payload["total_params"]),
            dense_params=int(payload["dense_params"]),
        )

    # ------------------------------------------------------------------ recovery
    def recover(
        self,
        model_id: str,
        *,
        steps: int = 12,
        learning_rate: float = 3e-4,
        trainable: str = "all",
    ) -> dict[str, Any]:
        record = self.registry.get(model_id)
        if record.parent_model_id is None:
            raise ValidationError("Recovery requires a model with a parent teacher.")
        teacher_record = self.registry.get(record.parent_model_id)
        student = self.load_record(record)
        teacher = self.load_record(teacher_record)
        texts = list(EvaluationConfig().calibration_texts) + [
            f"{anchor.prompt}\n{anchor.reference}" for anchor in self.anchors.load()
        ]
        distilled, report = distill(
            student.model,
            teacher.model,
            student.tokenizer,
            texts,
            config=DistillationConfig(
                steps=steps,
                learning_rate=learning_rate,
                trainable=trainable,
                max_length=96,
            ),
        )
        baseline = self._baseline(student)
        candidate_report = evaluate_model(
            "candidate", distilled, student.tokenizer, self._eval_config(quick=True), reference=teacher.model
        )
        gate = compare(baseline, candidate_report, thresholds=self.settings.thresholds).gate
        result: dict[str, Any] = {
            "model_id": model_id,
            "distillation": report.to_dict(),
            "gate": gate.model_dump(mode="json") if gate else None,
            "accepted": bool(gate and gate.status is GateStatus.PASS),
            "candidate": None,
        }
        if gate is not None and gate.status is GateStatus.PASS:
            new_record = self._persist_candidate(
                parent=record,
                model=distilled,
                tokenizer=student.tokenizer,
                operation=Operation.RECOVERY,
                state=ModelState.RECOVERED,
                gate=gate,
                evaluation=candidate_report,
                representation="dense",
                transformation={"distillation": report.to_dict()},
                bytes_before=record.artifact_bytes,
                parameters_before=record.parameters,
            )
            result["candidate"] = new_record.model_dump(mode="json")
        return result

    # ----------------------------------------------------------------- continual
    def memory_stats(self) -> dict[str, Any]:
        stats = self.memory.stats(anchor_categories=self.anchors.counts())
        return stats.model_dump(mode="json")

    def anchor_list(self) -> list[dict[str, Any]]:
        self.anchors.verify()
        return [anchor.model_dump(mode="json") for anchor in self.anchors.load()]

    def add_experience(
        self,
        *,
        task: dict[str, Any],
        candidate: str,
        reward: float = 1.0,
        domain: str = "manual",
        verifier: str = "human_attestation",
    ) -> dict[str, Any]:
        from .core.contracts import Episode
        from .core.hashing import hash_payload

        if not task.get("prompt"):
            raise ValidationError("Experience requires a task prompt.")
        episode = Episode(
            episode_hash=hash_payload({"task": task, "candidate": candidate, "verifier": verifier}),
            task={**task, "verifier": verifier},
            candidates=[candidate],
            rewards=[reward],
            domain=domain,
            source=MemorySource.HUMAN,
            success_rate=1.0 if reward > 0 else 0.0,
            verified=reward > 0,
        )
        added = self.memory.add(episode)
        return {"added": added, "stats": self.memory_stats()}

    def wake(
        self,
        model_id: str,
        *,
        group_size: int = 4,
        max_new_tokens: int = 12,
        generate_fn: Any | None = None,
    ) -> dict[str, Any]:
        loaded = self.load_record(self.registry.get(model_id))
        tasks = default_arithmetic_curriculum()
        report = run_wake(
            loaded.model,
            loaded.tokenizer,
            tasks,
            self.memory,
            config=WakeConfig(group_size=group_size, max_new_tokens=max_new_tokens),
            verifier=VerifierRegistry(enable_code=self.settings.enable_code_verifier),
            generate_fn=generate_fn,
            model_id=model_id,
        )
        self.audit.record(
            "continual.wake",
            subject=model_id,
            outcome="ok",
            detail={"stored": report.episodes_added},
        )
        return {"report": report.to_dict(), "memory": self.memory_stats()}

    def compute_fisher(self, model_id: str, *, rank: int = 4) -> dict[str, Any]:
        loaded = self.load_record(self.registry.get(model_id))
        from .continual.lora import attach_lora

        adapter = attach_lora(loaded.model, rank=rank, alpha=rank * 2, max_layers=4)
        texts = [f"{anchor.prompt}\n{anchor.reference}" for anchor in self.anchors.load()]
        from .evaluation.metrics import token_batches

        batches = token_batches(loaded.tokenizer, texts, max_length=96, batch_size=2)
        fisher = fisher_diagonal(
            loaded.model,
            batches,
            parameters=list(adapter.named_parameters().items()),
            device=next(loaded.model.parameters()).device,
        )
        path = self.paths.memory / f"fisher-{model_id}.safetensors"
        save_fisher(fisher, path)
        self.audit.record("continual.fisher", subject=model_id, outcome="ok")
        return {"path": str(path), "summary": fisher_summary(fisher)}

    def sleep(
        self,
        model_id: str,
        *,
        rank: int = 4,
        epochs: int = 1,
        learning_rate: float = 1e-3,
        trim_quantile: float = 0.5,
        merge_eta: float = 0.5,
        ogd_rank: int = 2,
        max_steps: int = 12,
    ) -> dict[str, Any]:
        record = self.registry.get(model_id)
        loaded = self.load_record(record)
        episodes = self.memory.all()
        if not episodes:
            raise ValidationError("No verified experiences are available for sleep.")
        anchors = self.anchors.sample(16, seed=42)
        config = SleepConfig(
            rank=rank,
            epochs=epochs,
            learning_rate=learning_rate,
            trim_quantile=trim_quantile,
            merge_eta=merge_eta,
            ogd_rank=ogd_rank,
            max_steps=max_steps,
        )
        fisher_path = self.paths.memory / f"fisher-{model_id}.safetensors"
        fisher = load_fisher(fisher_path) if fisher_path.exists() else None
        adapter, _working, report = train_adapter(
            loaded.model,
            loaded.tokenizer,
            episodes,
            anchors,
            config=config,
            fisher=fisher,
        )
        anchor_texts = [f"{anchor.prompt}" for anchor in anchors]
        bases = activation_basis(
            loaded.model,
            loaded.tokenizer,
            anchor_texts,
            adapter.targets,
            rank=ogd_rank,
            max_length=96,
        )
        outcome = build_safe_candidate(
            loaded.model,
            adapter,
            config=config,
            fisher=fisher,
            ogd_bases=bases,
            report=report,
        )
        baseline = self._baseline(loaded)
        candidate_report = evaluate_model(
            "candidate",
            outcome.candidate,
            loaded.tokenizer,
            self._eval_config(quick=True),
            reference=loaded.model,
        )
        gate = compare(
            baseline,
            candidate_report,
            thresholds=self.settings.thresholds.for_domain("research"),
        ).gate
        result: dict[str, Any] = {
            "model_id": model_id,
            "sleep": report.to_dict(),
            "gate": gate.model_dump(mode="json") if gate else None,
            "accepted": bool(gate and gate.status is GateStatus.PASS),
            "candidate": None,
            "memory": self.memory_stats(),
        }
        if gate is not None and gate.status is GateStatus.PASS:
            new_record = self._persist_candidate(
                parent=record,
                model=outcome.candidate,
                tokenizer=loaded.tokenizer,
                operation=Operation.CONSOLIDATION,
                state=ModelState.CONSOLIDATED,
                gate=gate,
                evaluation=candidate_report,
                representation="dense",
                transformation={"sleep": report.to_dict()},
                bytes_before=record.artifact_bytes,
                parameters_before=record.parameters,
            )
            result["candidate"] = new_record.model_dump(mode="json")
            self.audit.record("continual.consolidate", subject=new_record.model_id, outcome="pass")
        else:
            self.registry.add_transformation(
                TransformationRecord(
                    model_id=model_id,
                    operation=Operation.SLEEP,
                    config=config.__dict__,
                    result={
                        "gate": gate.model_dump(mode="json") if gate else None,
                        "discarded": True,
                        "sleep": report.to_dict(),
                    },
                )
            )
            self.audit.record("continual.discard", subject=model_id, outcome="rejected")
        return result

    def rollback(self, model_id: str, *, checkpoint_id: str | None = None) -> dict[str, Any]:
        record = self.registry.get(model_id)
        checkpoints = self.registry.checkpoints(model_id, limit=50)
        if not checkpoints:
            raise NotFoundError("No checkpoints are registered for this model.")
        checkpoint = next(
            (item for item in checkpoints if checkpoint_id and item.id == checkpoint_id),
            None if checkpoint_id else checkpoints[0],
        )
        if checkpoint is None:
            raise NotFoundError(f"Checkpoint not found: {checkpoint_id}")
        source = Path(checkpoint.path)
        if not source.exists():
            raise IntegrityError("Checkpoint files are missing.")
        new_id = f"mdl_{uuid.uuid4().hex[:16]}"
        destination = self.paths.model_dir(new_id)
        copy_artifact(source, destination)
        digest = sha256_artifact_dir(destination)
        if digest != checkpoint.sha256:
            raise IntegrityError(
                "Checkpoint hash mismatch during rollback.",
                hint="The checkpoint is corrupted; do not trust it.",
            )
        new_record = ModelRecord(
            model_id=new_id,
            name=f"{record.name} (rollback)",
            architecture=record.architecture,
            source=str(source),
            parent_model_id=model_id,
            version=record.version + 1,
            tokenizer=record.tokenizer,
            dtype=record.dtype,
            parameters=record.parameters,
            artifact_bytes=artifact_bytes(destination),
            sha256=digest,
            license=record.license,
            state=ModelState.IMPORTED,
            config={"parameters_before": record.parameters, "rollback_of": model_id},
            hardware=record.hardware,
        )
        self.registry.register(new_record)
        self.registry.transition(new_id, ModelState.INSPECTED)
        self.registry.transition(new_id, ModelState.ROLLED_BACK, note="rollback")
        self.registry.add_transformation(
            TransformationRecord(
                model_id=new_id,
                parent_model_id=model_id,
                operation=Operation.ROLLBACK,
                config={"checkpoint_id": checkpoint.id},
                result={"sha256": digest},
            )
        )
        with contextlib.suppress(Exception):
            self.registry.transition(model_id, ModelState.ROLLED_BACK)
        self.audit.record(
            "continual.rollback",
            subject=model_id,
            outcome="ok",
            detail={"restored": new_id},
        )
        return {
            "restored": new_record.model_dump(mode="json"),
            "checkpoint": checkpoint.model_dump(mode="json"),
        }

    # ------------------------------------------------------------------ artifacts
    def export(
        self,
        model_id: str,
        *,
        representation: str = "dense",
        quantization: str = "none",
    ) -> dict[str, Any]:
        record = self.registry.get(model_id)
        if not record.validated and record.state not in (ModelState.CONSOLIDATED, ModelState.VALIDATED):
            raise GateError(
                "Only validated or consolidated models can be exported.",
                hint="Run the quality gate and validate the model first.",
            )
        loaded = self.load_record(record)
        artifact_id = f"art_{uuid.uuid4().hex[:16]}"
        destination = self.ctx.artifacts.path_for(artifact_id, create=True)
        if quantization == "int8":
            save_quantized_int8_artifact(loaded.model, loaded.tokenizer, destination)
            representation = "quantized"
        elif representation == "mpo" or any(
            isinstance(module, MPOLinear) for module in loaded.model.modules()
        ):
            save_mpo_artifact(loaded.model, loaded.tokenizer, destination)
            representation = "mpo"
        else:
            save_dense_model(loaded.model, loaded.tokenizer, destination)
            representation = "dense"
        artifact_hash = sha256_artifact_dir(destination)
        bytes_after = artifact_bytes(destination)
        latest = self.registry.latest_evaluation(model_id)
        manifest = build_manifest(
            model_id=artifact_id,
            parent_model_id=model_id,
            operation=Operation.EXPORT,
            architecture=record.architecture,
            source_hash=record.sha256,
            artifact_hash=artifact_hash,
            parameters_before=record.parameters,
            parameters_after=record.parameters,
            bytes_before=record.artifact_bytes,
            bytes_after=bytes_after,
            transformations=[
                t.model_dump(mode="json") for t in self.registry.transformations(model_id)
            ],
            evaluation=latest.model_dump(mode="json") if latest else {},
            hardware=self.ctx.hardware.to_public(),
            dependencies={"torch": torch.__version__, "python": "3.12"},
            seed=int(record.config.get("seed", 42)),
            quality_gate=latest.gate.status if latest and latest.gate else GateStatus.INCONCLUSIVE,
            representation=representation,
            dtype=record.dtype,
            notes=["Artifact manifest excludes itself from the hashed artifact bytes."],
        )
        write_manifest(destination / "manifest.json", manifest)
        self.registry.add_checkpoint(
            CheckpointRecord(
                model_id=model_id,
                path=str(destination),
                sha256=artifact_hash,
                kind="consolidated",
                metadata={"artifact_id": artifact_id, "representation": representation},
            )
        )
        with contextlib.suppress(Exception):
            self.registry.transition(model_id, ModelState.EXPORTED)
        self.audit.record("artifact.export", subject=model_id, outcome="ok", detail={"artifact": artifact_id})
        return {
            "artifact_id": artifact_id,
            "path": str(destination),
            "manifest": manifest.model_dump(mode="json"),
            "bytes_after": bytes_after,
            "representation": representation,
        }

    def list_artifacts(self) -> list[ArtifactManifest]:
        manifests = self.ctx.artifacts.list()
        for directory in self.paths.models.iterdir():
            manifest_path = directory / "manifest.json"
            if manifest_path.exists():
                from .artifacts.manifests import load_manifest

                try:
                    manifests.append(load_manifest(manifest_path))
                except Exception as exc:
                    logger.warning(
                        "Skipping unreadable manifest %s: %s", manifest_path, type(exc).__name__
                    )
                    continue
        return manifests

    def verify_artifact(self, artifact_id: str) -> dict[str, Any]:
        directory = self.ctx.artifacts.path_for(artifact_id)
        from .artifacts.integrity import verify_artifact

        return verify_artifact(directory)

    # ----------------------------------------------------------------- inference
    def inference(
        self,
        model_id: str,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
    ) -> GenerationResult:
        if len(prompt) > self.settings.max_prompt_chars:
            raise ValidationError("Prompt exceeds the configured maximum length.")
        loaded = self.load_record(self.registry.get(model_id))
        result = generate(
            loaded.model,
            loaded.tokenizer,
            prompt,
            model_id=model_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        self.audit.record(
            "inference.generate",
            subject=model_id,
            outcome="ok",
            detail={"tokens": result.generated_tokens},
        )
        return result

    # ------------------------------------------------------------------ dashboard
    def dashboard(self) -> dict[str, Any]:
        models = self.registry.list_models(limit=500)
        states = self.registry.state_counts()
        total_bytes = sum(model.artifact_bytes for model in models)
        compression_ratios: list[float] = []
        for model in models:
            if model.state in (ModelState.COMPRESSED, ModelState.RECOVERED):
                parent = (
                    self.registry.get(model.parent_model_id) if model.parent_model_id else None
                )
                if parent and model.artifact_bytes:
                    compression_ratios.append(parent.artifact_bytes / model.artifact_bytes)
        recent_evaluations: list[dict[str, Any]] = []
        for model in models[:8]:
            report = self.registry.latest_evaluation(model.model_id)
            if report:
                perplexity = report.metrics.get("perplexity")
                recent_evaluations.append(
                    {
                        "model_id": model.model_id,
                        "name": model.name,
                        "suite": report.suite,
                        "created_at": report.created_at.isoformat(),
                        "gate": report.gate.status.value if report.gate else None,
                        "perplexity": perplexity.value if perplexity else None,
                    }
                )
        return {
            "models": len(models),
            "states": states,
            "total_bytes": total_bytes,
            "average_compression": (
                sum(compression_ratios) / len(compression_ratios) if compression_ratios else None
            ),
            "memory": self.memory_stats(),
            "hardware": self.ctx.hardware.to_public(),
            "recent_evaluations": recent_evaluations,
            "jobs": [job.model_dump(mode="json") for job in self.ctx.jobs.list()[:8]],
            "strategies": list_strategies(),
        }

    # --------------------------------------------------------------- persistence
    def _persist_candidate(
        self,
        *,
        parent: ModelRecord,
        model: torch.nn.Module,
        tokenizer: Any,
        operation: Operation,
        state: ModelState,
        gate: GateReport,
        evaluation: EvaluationReport,
        representation: str,
        transformation: dict[str, Any],
        bytes_before: int,
        parameters_before: int,
    ) -> ModelRecord:
        new_id = f"mdl_{uuid.uuid4().hex[:16]}"
        destination = self.paths.model_dir(new_id)
        if representation == "mpo":
            save_mpo_artifact(model, tokenizer, destination)
        else:
            save_dense_model(model, tokenizer, destination)
        digest = sha256_artifact_dir(destination)
        size = artifact_bytes(destination)
        parameters_after = count_parameters(model)
        record = ModelRecord(
            model_id=new_id,
            name=f"{parent.name.split(' · ')[0]} · {operation.value}",
            architecture=parent.architecture,
            source=str(destination),
            parent_model_id=parent.model_id,
            version=parent.version + 1,
            tokenizer=parent.tokenizer,
            dtype=parent.dtype,
            parameters=parameters_after,
            artifact_bytes=size,
            sha256=digest,
            license=parent.license,
            state=ModelState.IMPORTED,
            config={
                "parameters_before": parameters_before,
                "representation": representation,
                "operation": operation.value,
                "seed": 42,
            },
            metrics=dict(evaluation.metrics.items()),
            hardware=self.ctx.hardware.to_public(),
        )
        self.registry.register(record)
        self.registry.transition(new_id, ModelState.INSPECTED)
        if state is ModelState.CONSOLIDATED:
            self.registry.transition(new_id, ModelState.LEARNING_CANDIDATE)
        self.registry.transition(new_id, state, note=f"{operation.value} accepted")
        if gate.status is GateStatus.PASS:
            self.registry.mark_validated(new_id)
        evaluation = evaluation.model_copy(update={"model_id": new_id})
        self.registry.add_evaluation(evaluation)
        self.registry.add_checkpoint(
            CheckpointRecord(
                model_id=new_id,
                path=str(destination),
                sha256=digest,
                kind="candidate" if state is not ModelState.CONSOLIDATED else "consolidated",
                parent_checkpoint=parent.model_id,
                metadata={"operation": operation.value},
            )
        )
        manifest = build_manifest(
            model_id=new_id,
            parent_model_id=parent.model_id,
            operation=operation,
            architecture=parent.architecture,
            source_hash=parent.sha256,
            artifact_hash=digest,
            parameters_before=parameters_before,
            parameters_after=parameters_after,
            bytes_before=bytes_before,
            bytes_after=size,
            transformations=[transformation],
            evaluation=evaluation.model_dump(mode="json"),
            hardware=self.ctx.hardware.to_public(),
            dependencies={"torch": torch.__version__, "python": "3.12"},
            seed=42,
            quality_gate=gate.status,
            representation=representation,
            dtype=parent.dtype,
        )
        write_manifest(destination / "manifest.json", manifest)
        return self.registry.get(new_id)


__all__ = ["ForgeContext", "ForgeService"]

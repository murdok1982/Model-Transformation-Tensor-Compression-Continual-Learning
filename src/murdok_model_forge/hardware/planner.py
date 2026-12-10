"""Memory planning: refuse jobs whose projected peak exceeds the budget."""

from __future__ import annotations

from dataclasses import dataclass

from .detection import HardwareProfile


@dataclass(frozen=True)
class MemoryPlan:
    operation: str
    required_bytes: int
    available_bytes: int
    feasible: bool
    mode: str
    reason: str = ""
    breakdown: dict[str, int] | None = None

    @property
    def required_gib(self) -> float:
        return round(self.required_bytes / 1024**3, 3)

    @property
    def available_gib(self) -> float:
        return round(self.available_bytes / 1024**3, 3)

    def to_dict(self) -> dict[str, object]:
        return {
            "operation": self.operation,
            "required_gib": self.required_gib,
            "available_gib": self.available_gib,
            "feasible": self.feasible,
            "mode": self.mode,
            "reason": self.reason,
            "breakdown": self.breakdown or {},
        }


def model_state_bytes(parameters: int, bytes_per_parameter: int = 4) -> int:
    return int(parameters) * bytes_per_parameter


def plan_inference(parameters: int, hardware: HardwareProfile, *, bytes_per_parameter: int = 2) -> MemoryPlan:
    weights = model_state_bytes(parameters, bytes_per_parameter)
    activations = int(weights * 0.25) + 64 * 1024**2
    required = weights + activations
    available = _available(hardware)
    return MemoryPlan(
        operation="inference",
        required_bytes=required,
        available_bytes=available,
        feasible=required <= available,
        mode=_mode(hardware),
        reason="" if required <= available else "Projected inference peak exceeds available memory.",
        breakdown={"weights": weights, "activations": activations},
    )


def plan_ablation(parameters: int, hardware: HardwareProfile, *, dtype_bytes: int = 4) -> MemoryPlan:
    base = model_state_bytes(parameters, dtype_bytes)
    candidate = model_state_bytes(parameters, dtype_bytes)
    captures = 256 * 1024**2
    required = base + candidate + captures
    available = _available(hardware)
    return MemoryPlan(
        operation="ablation",
        required_bytes=required,
        available_bytes=available,
        feasible=required <= available,
        mode=_mode(hardware),
        reason="" if required <= available else "Ablation holds base and candidate copies simultaneously.",
        breakdown={"base": base, "candidate": candidate, "activation_buffers": captures},
    )


def plan_compression(
    parameters: int,
    hardware: HardwareProfile,
    *,
    dtype_bytes: int = 4,
    order: int = 4,
) -> MemoryPlan:
    weights = model_state_bytes(parameters, dtype_bytes)
    # Tensorisation copies the full matrix; the TT sweep keeps one residual at a time.
    tensorised = weights
    cores = int(weights * 0.6)
    peak = weights + max(tensorised, cores)
    available = _available(hardware)
    return MemoryPlan(
        operation="compression",
        required_bytes=peak,
        available_bytes=available,
        feasible=peak <= available,
        mode=_mode(hardware),
        reason=(
            ""
            if peak <= available
            else "Tensorisation peak exceeds available memory; use a smaller model or layer streaming."
        ),
        breakdown={"weights": weights, "tensorised_copy": tensorised, "cores": cores, "order": order},
    )


def plan_training(
    parameters: int,
    hardware: HardwareProfile,
    *,
    lora_parameters: int,
    dtype_bytes: int = 4,
) -> MemoryPlan:
    base = model_state_bytes(parameters, dtype_bytes)
    adapter = model_state_bytes(max(lora_parameters, 1), 4)
    optimizer = adapter * 3  # AdamW m, v, master copy for adapter only
    grads = adapter
    activations = 256 * 1024**2
    required = base + adapter + optimizer + grads + activations
    available = _available(hardware)
    return MemoryPlan(
        operation="sleep_training",
        required_bytes=required,
        available_bytes=available,
        feasible=required <= available,
        mode=_mode(hardware),
        reason="" if required <= available else "Adapter training peak exceeds available memory.",
        breakdown={
            "base_weights": base,
            "adapter": adapter,
            "optimizer": optimizer,
            "grads": grads,
            "activations": activations,
        },
    )


def require_feasible(plan: MemoryPlan) -> MemoryPlan:
    if not plan.feasible:
        from ..core.errors import ResourceError

        raise ResourceError(
            plan.reason or "Insufficient memory for the requested operation.",
            context={"required_gib": plan.required_gib, "available_gib": plan.available_gib},
        )
    return plan


def _available(hardware: HardwareProfile) -> int:
    if hardware.cuda_available and hardware.vram_total_bytes > 0:
        # Conservative: use half of total VRAM for the operation.
        return int(hardware.vram_total_bytes * 0.5)
    return int(hardware.ram_available_bytes * 0.7)


def _mode(hardware: HardwareProfile) -> str:
    return "GPU" if hardware.cuda_available else "CPU"


__all__ = [
    "MemoryPlan",
    "model_state_bytes",
    "plan_ablation",
    "plan_compression",
    "plan_inference",
    "plan_training",
    "require_feasible",
]

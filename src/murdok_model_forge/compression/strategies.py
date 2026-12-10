"""Compression strategies translated into explicit budgets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..core.errors import ValidationError

Strategy = Literal[
    "QUALITY_FIRST",
    "BALANCED",
    "MEMORY_FIRST",
    "LATENCY_FIRST",
    "CUSTOM_BUDGET",
]


@dataclass(frozen=True)
class CompressionStrategy:
    name: str
    target_reduction: float
    max_rank: int
    min_rank: int
    order: int
    description: str


_STRATEGIES: dict[str, CompressionStrategy] = {
    "QUALITY_FIRST": CompressionStrategy(
        "QUALITY_FIRST", 0.25, 48, 4, 4, "Conservative reduction, higher bond ranks."
    ),
    "BALANCED": CompressionStrategy(
        "BALANCED", 0.50, 32, 2, 4, "Default trade-off between bytes and fidelity."
    ),
    "MEMORY_FIRST": CompressionStrategy(
        "MEMORY_FIRST", 0.72, 16, 1, 4, "Aggressive reduction; quality recovery recommended."
    ),
    "LATENCY_FIRST": CompressionStrategy(
        "LATENCY_FIRST", 0.35, 24, 2, 3, "Prefers order-3 tensorisation for shorter contraction paths."
    ),
    "CUSTOM_BUDGET": CompressionStrategy(
        "CUSTOM_BUDGET", 0.50, 32, 1, 4, "Explicit parameter budget supplied by the operator."
    ),
}


def get_strategy(name: str) -> CompressionStrategy:
    if name not in _STRATEGIES:
        raise ValidationError(
            f"Unknown compression strategy: {name}",
            hint="Use QUALITY_FIRST, BALANCED, MEMORY_FIRST, LATENCY_FIRST or CUSTOM_BUDGET.",
        )
    return _STRATEGIES[name]


def list_strategies() -> list[dict[str, object]]:
    return [
        {
            "name": strategy.name,
            "target_reduction": strategy.target_reduction,
            "max_rank": strategy.max_rank,
            "min_rank": strategy.min_rank,
            "order": strategy.order,
            "description": strategy.description,
        }
        for strategy in _STRATEGIES.values()
    ]


__all__ = ["CompressionStrategy", "Strategy", "get_strategy", "list_strategies"]

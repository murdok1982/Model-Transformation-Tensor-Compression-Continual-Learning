"""MPO linear layer: direct contraction without materialising dense weights."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from ..core.errors import DtypeError, ShapeError
from .tensorize import TensorShape, crop, from_factors
from .tt_svd import RankSpec, reconstruct_from_cores, tt_svd


def _validate_cores(cores: list[torch.Tensor], shape: TensorShape) -> None:
    if len(cores) != shape.order:
        raise ShapeError(f"Expected {shape.order} cores, got {len(cores)}.")
    for index, core in enumerate(cores):
        if core.dim() != 4:
            raise ShapeError(f"Core {index} must be 4-D.")
        expected_rank = 1 if index == 0 else int(cores[index - 1].shape[-1])
        if tuple(core.shape[:3]) != (expected_rank, shape.out_factors[index], shape.in_factors[index]):
            raise ShapeError(f"Core {index} has an inconsistent shape.")
    if int(cores[-1].shape[-1]) != 1:
        raise ShapeError("Last core must have trailing bond rank 1.")


class MPOLinear(nn.Module):
    """Matrix-product-operator replacement for ``nn.Linear``."""

    def __init__(
        self,
        cores: list[torch.Tensor],
        shape: TensorShape,
        bias: torch.Tensor | None = None,
        *,
        method: str = "tt_svd",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        _validate_cores(cores, shape)
        self.shape = shape
        self.in_features = shape.logical_in
        self.out_features = shape.logical_out
        self.padded_in = shape.padded_in
        self.padded_out = shape.padded_out
        self.method = method
        self.metadata = metadata or {}
        self.cores = nn.ParameterList([nn.Parameter(core.detach().clone()) for core in cores])
        if bias is None:
            self.register_parameter("bias", None)
        else:
            if tuple(bias.shape) != (self.out_features,):
                raise ShapeError("Bias shape must equal (out_features,).")
            self.bias = nn.Parameter(bias.detach().clone())

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        shape: TensorShape,
        spec: RankSpec | None = None,
        *,
        bias: torch.Tensor | None = None,
    ) -> tuple[MPOLinear, Any]:
        result = tt_svd(weight, shape, spec)
        layer = cls(result.cores, shape, bias, method=result.method)
        return layer, result

    @classmethod
    def from_factors(
        cls,
        cores: list[torch.Tensor],
        out_factors: tuple[int, ...],
        in_factors: tuple[int, ...],
        logical_out: int,
        logical_in: int,
        bias: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> MPOLinear:
        shape = from_factors(out_factors, in_factors, logical_out, logical_in)
        return cls(cores, shape, bias, **kwargs)

    @property
    def ranks(self) -> tuple[int, ...]:
        return (*(int(core.shape[0]) for core in self.cores), 1)

    @property
    def weight_numel(self) -> int:
        return sum(int(core.numel()) for core in self.cores)

    def compression_stats(self) -> dict[str, Any]:
        dense = self.in_features * self.out_features
        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "order": self.shape.order,
            "out_factors": list(self.shape.out_factors),
            "in_factors": list(self.shape.in_factors),
            "ranks": list(self.ranks),
            "params": self.weight_numel,
            "dense_params": dense,
            "parameter_reduction": 1.0 - self.weight_numel / dense if dense else 0.0,
            "compression_ratio": dense / self.weight_numel if self.weight_numel else 0.0,
            "padding_overhead": self.shape.padding_overhead,
            "method": self.method,
            "dtype": str(self.cores[0].dtype).replace("torch.", ""),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ShapeError(f"Input has {x.shape[-1]} features; expected {self.in_features}.")
        core_dtype = self.cores[0].dtype
        if x.dtype != core_dtype:
            raise DtypeError(
                f"Input dtype {x.dtype} does not match core dtype {core_dtype}.",
                hint="Cast the input explicitly; no silent upcast is performed.",
            )
        lead = x.shape[:-1]
        flat = x.reshape(-1, self.in_features)
        if flat.shape[0] == 0:
            return flat.new_zeros((0, self.out_features)).reshape(*lead, self.out_features)
        out = self._contract(flat)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*lead, self.out_features)

    def _contract(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        if self.padded_in != self.in_features:
            x = torch.cat(
                [x, x.new_zeros(batch, self.padded_in - self.in_features)], dim=1
            )
        accumulator = x.reshape(batch, 1, self.padded_in, 1)
        for index, core in enumerate(self.cores):
            m = self.shape.out_factors[index]
            n = self.shape.in_factors[index]
            m_done, n_rest, rank_prev = (
                accumulator.shape[1],
                accumulator.shape[2],
                accumulator.shape[3],
            )
            n_next = n_rest // n
            viewed = accumulator.reshape(batch, m_done, n, n_next, rank_prev)
            accumulator = torch.einsum("boiqp,puia->bouqa", viewed, core)
            accumulator = accumulator.reshape(batch, m_done * m, n_next, core.shape[-1])
        if accumulator.shape[2] != 1 or accumulator.shape[3] != 1:
            raise ShapeError("Contraction did not collapse bond dimensions.")
        return accumulator.reshape(batch, self.padded_out)[:, : self.out_features]

    def reconstruct_weight(self) -> torch.Tensor:
        """Materialise dense weights. Tests/export only; never used by forward."""
        padded = reconstruct_from_cores([core.detach() for core in self.cores], self.shape)
        return crop(padded, self.shape)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"order={self.shape.order}, ranks={list(self.ranks)}, "
            f"bias={self.bias is not None}"
        )


def estimate_contraction_flops(shape: TensorShape, ranks: tuple[int, ...], tokens: int) -> int:
    total = 0
    prefix = 1
    for k in range(shape.order):
        prefix *= shape.out_factors[k]
        total += 2 * tokens * prefix * shape.in_factors[k] * ranks[k] * ranks[k + 1]
    return total


def estimate_peak_tokens(shape: TensorShape, ranks: tuple[int, ...]) -> int:
    peak = 0
    prefix = 1
    for k in range(shape.order):
        prefix *= shape.out_factors[k]
        peak = max(peak, prefix * ranks[k + 1])
    return peak


__all__ = ["MPOLinear", "estimate_contraction_flops", "estimate_peak_tokens", "math"]

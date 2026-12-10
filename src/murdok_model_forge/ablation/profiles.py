"""Experimental ablation profiles with bounded, validated parameters."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ..core.errors import ValidationError

TargetKind = Literal["attn_out", "mlp_out", "moe_out"]


def _default_target_kinds() -> list[TargetKind]:
    return ["attn_out", "mlp_out", "moe_out"]

ProfileName = Literal["CONSERVATIVE", "BALANCED", "RESEARCH", "CUSTOM"]


class AblationProfile(BaseModel):
    model_config = {"extra": "forbid"}

    name: ProfileName = "BALANCED"
    layer_start: float = Field(default=0.45, ge=0.0, le=1.0)
    layer_end: float = Field(default=0.95, ge=0.0, le=1.0)
    scale: float = Field(default=0.8, ge=0.0, le=1.0)
    norm_mode: Literal["none", "row", "frobenius"] = "none"
    target_kinds: list[TargetKind] = Field(default_factory=_default_target_kinds)
    layers: list[int] | None = None
    eval_fraction: float = Field(default=0.25, ge=0.0, le=0.5)
    max_kl: float = Field(default=0.10, ge=0.0, le=10.0)
    max_perplexity_increase: float = Field(default=0.15, ge=0.0, le=10.0)
    max_capability_drop: float = Field(default=0.05, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_range(self) -> AblationProfile:
        if self.layer_end <= self.layer_start:
            raise ValueError("layer_end must be greater than layer_start.")
        if not self.target_kinds:
            raise ValueError("At least one target kind is required.")
        return self


PRESETS: dict[str, AblationProfile] = {
    "CONSERVATIVE": AblationProfile(
        name="CONSERVATIVE",
        layer_start=0.55,
        layer_end=0.85,
        scale=0.6,
        max_kl=0.05,
        max_perplexity_increase=0.08,
        max_capability_drop=0.03,
    ),
    "BALANCED": AblationProfile(),
    "RESEARCH": AblationProfile(
        name="RESEARCH",
        layer_start=0.30,
        layer_end=1.0,
        scale=1.0,
        max_kl=0.25,
        max_perplexity_increase=0.35,
        max_capability_drop=0.10,
    ),
}


def get_profile(name: str, overrides: dict[str, object] | None = None) -> AblationProfile:
    from pydantic import ValidationError as PydanticValidationError

    if name == "CUSTOM":
        if not overrides:
            raise ValidationError("CUSTOM profile requires explicit parameters.")
        payload = {"name": "CUSTOM", **overrides}
        try:
            return AblationProfile.model_validate(payload)
        except PydanticValidationError as exc:
            raise ValidationError(
                "Invalid custom ablation profile.",
                context={"errors": len(exc.errors())},
            ) from exc
    if name not in PRESETS:
        raise ValidationError(
            f"Unknown profile: {name}",
            hint="Use CONSERVATIVE, BALANCED, RESEARCH or CUSTOM.",
        )
    profile = PRESETS[name]
    if overrides:
        try:
            profile = AblationProfile.model_validate(
                {**profile.model_dump(), **overrides, "name": profile.name}
            )
        except PydanticValidationError as exc:
            raise ValidationError(
                "Invalid profile override.",
                context={"errors": len(exc.errors())},
            ) from exc
    return profile


__all__ = ["PRESETS", "AblationProfile", "ProfileName", "get_profile"]

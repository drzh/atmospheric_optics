"""Halo and sundog probability rules."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from optics_models.probability import source_path_visibility
from optics_models.combination import ModelComponents, combine_log, elevation_gate
from optics_models.probability import (
    DEFAULT_WEIGHTS,
    ModelWeights,
    gaussian,
    numeric_feature,
    unit_feature,
)


@dataclass(frozen=True)
class HaloParameters:
    geometry_mu: float = 20.0
    geometry_sigma: float = 20.0
    weights: ModelWeights = field(default_factory=lambda: DEFAULT_WEIGHTS)


@dataclass(frozen=True)
class ParheliaParameters:
    geometry_mu: float = 20.0
    geometry_sigma: float = 15.0
    plate_alignment_default: float = 0.5
    weights: ModelWeights = field(default_factory=lambda: DEFAULT_WEIGHTS)


DEFAULT_HALO_PARAMETERS = HaloParameters()
DEFAULT_PARHELIA_PARAMETERS = ParheliaParameters()


def _source_elevation(features: Mapping[str, float]) -> float:
    elevation = numeric_feature(features, "source_elevation")
    if math.isfinite(elevation):
        return elevation
    return numeric_feature(features, "solar_elevation")


def _ice_crystal_terms(features: Mapping[str, float]) -> tuple[float, float]:
    physical = unit_feature(features, "ice_presence") * unit_feature(features, "thin_cirrus")
    visibility = source_path_visibility(features, ice_display=True)
    return physical, visibility


def predict_halo(
    features: Mapping[str, float],
    parameters: HaloParameters = DEFAULT_HALO_PARAMETERS,
    *,
    return_components: bool = False,
) -> float | ModelComponents:
    """Predict the probability of halo conditions."""

    physical, visibility = _ice_crystal_terms(features)
    elevation = _source_elevation(features)
    eligible = elevation_gate(elevation, -1.0, include_minimum=False)
    geometry = min(1.0, max(0.0, (elevation + 1.0) / 6.0)) if eligible else 0.0

    return combine_log(
        physical,
        visibility,
        geometry,
        parameters.weights,
        return_components=return_components, geometry_eligible=eligible,
    )


def predict_parhelia(
    features: Mapping[str, float],
    parameters: ParheliaParameters = DEFAULT_PARHELIA_PARAMETERS,
    *,
    return_components: bool = False,
) -> float | ModelComponents:
    """Predict the probability of sundog conditions."""

    physical, visibility = _ice_crystal_terms(features)
    alignment = unit_feature(features, "plate_alignment", default=parameters.plate_alignment_default)
    physical *= alignment
    geometry = gaussian(
        _source_elevation(features),
        mu=parameters.geometry_mu,
        sigma=parameters.geometry_sigma,
    )
    eligible = elevation_gate(_source_elevation(features), 0.0, 61.0, include_maximum=False)
    if not eligible:
        geometry = 0.0
    return combine_log(
        physical,
        visibility,
        geometry,
        parameters.weights,
        return_components=return_components, geometry_eligible=eligible,
    )

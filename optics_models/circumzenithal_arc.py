"""Circumzenithal arc probability rules."""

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
class CzaParameters:
    geometry_mu: float = 22.0
    geometry_sigma: float = 5.0
    weights: ModelWeights = field(default_factory=lambda: DEFAULT_WEIGHTS)


DEFAULT_CZA_PARAMETERS = CzaParameters()
CZA_MAX_ELEVATION = 32.0


def predict_cza(
    features: Mapping[str, float],
    parameters: CzaParameters = DEFAULT_CZA_PARAMETERS,
    *,
    return_components: bool = False,
) -> float | ModelComponents:
    """Predict the probability of a circumzenithal arc."""

    physical = unit_feature(features, "ice_presence") * unit_feature(features, "thin_cirrus")
    physical *= unit_feature(features, "plate_alignment", default=0.5)
    visibility = source_path_visibility(features, ice_display=True)
    solar_elevation = numeric_feature(features, "solar_elevation")
    eligible = elevation_gate(solar_elevation, 0.0, CZA_MAX_ELEVATION, include_maximum=False)
    geometry = gaussian(
        solar_elevation,
        mu=parameters.geometry_mu,
        sigma=parameters.geometry_sigma,
    ) if eligible else 0.0

    return combine_log(
        physical,
        visibility,
        geometry,
        parameters.weights,
        return_components=return_components, geometry_eligible=eligible,
    )

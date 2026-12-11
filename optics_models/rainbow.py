"""Rainbow probability rules."""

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
    nonnegative_feature,
    numeric_feature,
    sigmoid,
    unit_feature,
)


@dataclass(frozen=True)
class RainbowParameters:
    precipitation_sigmoid_k: float = 5.0
    precipitation_sigmoid_x0: float = 0.1
    geometry_mu: float = 20.0
    geometry_sigma: float = 15.0
    weights: ModelWeights = field(default_factory=lambda: DEFAULT_WEIGHTS)


DEFAULT_RAINBOW_PARAMETERS = RainbowParameters()
PRIMARY_BOW_MAX_ELEVATION = 42.0
SECONDARY_BOW_RED_ELEVATION = 51.0
SECONDARY_BOW_MAX_ELEVATION = 54.0


@dataclass(frozen=True)
class SecondaryRainbowParameters(RainbowParameters):
    geometry_sigma: float = 20.0
    # A fainter bow needs better illumination/contrast; this is a heuristic weight.
    weights: ModelWeights = field(default_factory=lambda: ModelWeights(visibility=2.0))


DEFAULT_SECONDARY_RAINBOW_PARAMETERS = SecondaryRainbowParameters()


def _source_elevation(features: Mapping[str, float]) -> float:
    elevation = numeric_feature(features, "source_elevation")
    if math.isfinite(elevation):
        return elevation
    return numeric_feature(features, "solar_elevation")


def _bow_terms(features: Mapping[str, float], parameters: RainbowParameters) -> tuple[float, float]:
    """Shared rain and illumination terms, independent of primary-bow geometry."""
    precipitation = nonnegative_feature(features, "antisolar_precipitation", default=nonnegative_feature(features, "precipitation"))
    dry_baseline = sigmoid(0.0, k=parameters.precipitation_sigmoid_k, x0=parameters.precipitation_sigmoid_x0)
    rain_response = sigmoid(
        precipitation,
        k=parameters.precipitation_sigmoid_k,
        x0=parameters.precipitation_sigmoid_x0,
    )
    # A logistic offset alone assigns substantial support to completely dry air.
    physical = max(0.0, rain_response - dry_baseline) / max(1e-9, 1.0 - dry_baseline)
    visibility = source_path_visibility(features)
    return physical, visibility


def predict_rainbow(
    features: Mapping[str, float],
    parameters: RainbowParameters = DEFAULT_RAINBOW_PARAMETERS,
    *,
    return_components: bool = False,
) -> float | ModelComponents:
    """Predict the probability of primary-rainbow conditions."""

    physical, visibility = _bow_terms(features, parameters)
    source_elevation = _source_elevation(features)
    eligible = elevation_gate(source_elevation, 0.0, PRIMARY_BOW_MAX_ELEVATION, include_maximum=False)
    geometry = gaussian(
        source_elevation,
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


def predict_secondary_rainbow(
    features: Mapping[str, float],
    parameters: SecondaryRainbowParameters = DEFAULT_SECONDARY_RAINBOW_PARAMETERS,
    *,
    return_components: bool = False,
) -> float | ModelComponents:
    """Model the fainter secondary bow, including partial color arcs above 51 degrees."""

    physical, visibility = _bow_terms(features, parameters)
    elevation = _source_elevation(features)
    geometry = 0.0
    eligible = elevation_gate(elevation, 0.0, SECONDARY_BOW_MAX_ELEVATION, include_maximum=False)
    if eligible:
        # Between the red and violet angular radii only part of the spectrum remains above the horizon.
        visible_band = min(1.0, (SECONDARY_BOW_MAX_ELEVATION - elevation) / (SECONDARY_BOW_MAX_ELEVATION - SECONDARY_BOW_RED_ELEVATION))
        geometry = visible_band * gaussian(elevation, mu=parameters.geometry_mu, sigma=parameters.geometry_sigma)
    return combine_log(physical, visibility, geometry, parameters.weights, return_components=return_components, geometry_eligible=eligible)

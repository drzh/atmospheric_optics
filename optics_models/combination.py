"""Probability combination helper for atmospheric optics models."""

from __future__ import annotations

import math
from dataclasses import dataclass

from optics_models.probability import DEFAULT_WEIGHTS, ModelWeights, clamp

LOG_COMBINE_EPSILON = 1e-9


@dataclass(frozen=True)
class ModelComponents:
    probability: float
    physical: float
    visibility: float
    geometry: float
    geometry_eligible: bool | None = None


def combine_log(
    physical: float,
    visibility: float,
    geometry: float,
    weights: ModelWeights = DEFAULT_WEIGHTS,
    epsilon: float = LOG_COMBINE_EPSILON,
    *,
    return_components: bool = False,
    geometry_eligible: bool | None = None,
) -> float | ModelComponents:
    """Combine model components with the weighted log formulation."""

    clamped_physical = clamp(physical)
    clamped_visibility = clamp(visibility)
    clamped_geometry = clamp(geometry)
    safe_epsilon = epsilon if math.isfinite(epsilon) and epsilon > 0.0 else LOG_COMBINE_EPSILON
    combined_score = (
        (weights.physical * math.log(clamped_physical + safe_epsilon))
        + (weights.visibility * math.log(clamped_visibility + safe_epsilon))
        + (weights.geometry * math.log(clamped_geometry + safe_epsilon))
    )
    probability = (
        clamp(math.exp(combined_score))
        if clamped_physical > 0.0 and clamped_visibility > 0.0 and clamped_geometry > 0.0
        else 0.0
    )
    if return_components:
        return ModelComponents(
            probability=probability,
            physical=clamped_physical,
            visibility=clamped_visibility,
            geometry=clamped_geometry,
            geometry_eligible=geometry_eligible,
        )
    return probability


def elevation_gate(
    elevation: float, minimum: float, maximum: float = 90.0,
    *, include_minimum: bool = True, include_maximum: bool = True,
) -> bool | None:
    """Explicit geometric opportunity, including an unknown input state."""
    if not math.isfinite(elevation):
        return None
    if (elevation < minimum or elevation > maximum
        or (not include_minimum and elevation == minimum)
        or (not include_maximum and elevation == maximum)):
        return False
    return True

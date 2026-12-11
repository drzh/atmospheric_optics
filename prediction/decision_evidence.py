"""Evidence for the actual spatial and directional contributors to a slot."""

from __future__ import annotations

import math

from optics_models.combination import ModelComponents
from prediction.thresholds import GateEvidence


BOWS = {"rainbow", "secondary_rainbow", "moonbow"}
ICE_DISPLAYS = {
    "halo", "parhelia", "cza", "circumhorizontal_arc", "upper_tangent_arc",
    "sun_pillar", "lunar_halo", "paraselenae", "lunar_pillar",
}


def _number(values, name):
    value = values.get(name)
    if isinstance(value, (float, int)) and math.isfinite(value):
        return value
    return None


def _known(values, *names):
    return all(_number(values, name) is not None for name in names)


def point_evidence(phenomenon, components: ModelComponents | None, features, weather) -> GateEvidence:
    if components is None:
        return GateEvidence()
    geometry = components.geometry_eligible
    if _number(features, "is_lunar") == 1.0:
        darkness = _number(features, "sky_darkness")
        if darkness == 0:
            geometry = False
        elif darkness is None and geometry is not False:
            geometry = None

    source_gap = _number(features, "source_gap")
    obstruction_known = _known(features, "source_cloud_cover_low", "source_cloud_cover_mid") or source_gap == 0
    optical_depth_known = any(_known(weather, key) for key in (
        "cloud_optical_depth", "cloud_optical_thickness", "condensate_proxy",
    ))
    if phenomenon in BOWS:
        # The center-rain fallback has no antisource evidence.
        physical_known = _known(features, "antisolar_precipitation") and (_number(features, "antisolar_rain_samples") or 0) > 0
    elif phenomenon == "fogbow":
        physical_known = _known(features, "fog_presence") or _known(features, "antisolar_fog_presence")
    elif phenomenon == "anticrepuscular_rays":
        physical_known = _known(features, "source_cloud_fraction", "antisolar_cloud_fraction")
    elif phenomenon == "crepuscular_rays":
        physical_known = _known(features, "cloud_cover_total", "cloud_variability")
    elif phenomenon in ICE_DISPLAYS:
        surface_ice = _number(features, "ice_crystals_surface")
        if phenomenon in {"sun_pillar", "lunar_pillar"} and surface_ice is not None and surface_ice > 0:
            physical_known = True
        else:
            phase_known = any(_known(weather, key) for key in (
                "ice_phase", "ice_cloud_fraction", "temp_250", "ice_200mb", "ice_250mb", "ice_300mb",
            ))
            cover = _number(features, "cirrus_coverage")
            physical_known = cover == 0 or (cover is not None and phase_known and optical_depth_known)
    else:  # Solar and lunar coronae
        physical_known = optical_depth_known and (
            _known(features, "cloud_variability") or _known(features, "cloud_particle_size_cv")
            or _number(features, "cloud_optical_thickness") == 0
        )

    visibility_known = obstruction_known and (
        phenomenon in ICE_DISPLAYS or optical_depth_known or source_gap == 0
    )
    if phenomenon == "anticrepuscular_rays":
        visibility_known = _known(features, "antisolar_cloud_fraction") and optical_depth_known
    if _number(features, "is_lunar") == 1.0:
        visibility_known = visibility_known and _known(features, "moon_phase", "sky_darkness")
    passes = None
    if (physical_known and components.physical == 0) or (visibility_known and components.visibility == 0):
        passes = False
    elif physical_known and visibility_known:
        passes = components.physical > 0 and components.visibility > 0
    return GateEvidence(
        geometry, passes, physical_known and visibility_known,
        physical_support=components.physical if physical_known else None,
        visibility=components.visibility if visibility_known else None,
    )


def aggregate_evidence(evidence, scores, weights) -> GateEvidence:
    # The weighted blend uses every positive-weight score in its mean and its local peak.
    # Require positive contributors to establish the inputs used for notification.
    valid = [(gate, score) for gate, score, weight in zip(evidence, scores, weights) if weight > 0 and math.isfinite(score)]
    positives = [gate for gate, score in valid if score > 0]
    active = positives or [gate for gate, _ in valid if gate.geometry_eligible is not False]
    geometry = _any_known(gate.geometry_eligible for gate, _ in valid)
    essential = bool(active) and all(gate.essential_input is True for gate in active)
    ingredient = _any_known(gate.required_ingredient for gate in active)
    if positives:
        if any(gate.geometry_eligible is False or gate.required_ingredient is False for gate in positives):
            ingredient = False
        elif not all(gate.geometry_eligible is True and gate.required_ingredient is True for gate in positives):
            ingredient = None
    return GateEvidence(
        geometry, ingredient, essential,
        physical_support=_minimum_known(gate.physical_support for gate in active),
        visibility=_minimum_known(gate.visibility for gate in active),
    )


def _any_known(values):
    values = tuple(values)
    if True in values:
        return True
    if values and all(value is False for value in values):
        return False
    return None


def _minimum_known(values):
    values = tuple(values)
    return min(values) if values and all(value is not None for value in values) else None

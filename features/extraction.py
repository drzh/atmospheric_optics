"""Feature engineering for atmospheric optics rules."""

from __future__ import annotations

import math
from typing import Mapping

from astronomy.lunar import optical_airmass, relative_moonlight
from clouds.classification import classify_clouds
from features.ice_clouds import compute_thin_cirrus
from features.cloud_dynamics import (
    compute_cloud_variability,
    compute_plate_alignment,
    compute_wind_stability,
)

OPTICAL_THICKNESS_CONDENSATE_WEIGHT = 0.6
OPTICAL_THICKNESS_HUMIDITY_WEIGHT = 0.4
OPTICAL_THICKNESS_CIRRUS_FALLBACK_SCALE = 0.5
TWILIGHT_VISIBILITY_SIGMOID_K = 1.5
TWILIGHT_VISIBILITY_SIGMOID_X0 = -2.0


def compute_features(
    weather: Mapping[str, object],
    source: Mapping[str, object],
    *,
    illumination: str = "solar",
    solar: Mapping[str, object] | None = None,
) -> dict[str, float]:
    """Compute rule-friendly features from weather and source-position inputs."""

    source_elevation = _coerce_float(source.get("elevation"))
    source_azimuth = _coerce_float(source.get("azimuth"))
    cirrus_coverage = _normalize_fraction(
        weather.get("cirrus_coverage", weather.get("cloud_cover_high"))
    )
    cloud_optical_thickness = _normalize_fraction(weather.get("cloud_optical_thickness"))
    has_supplied_thickness = math.isfinite(cloud_optical_thickness)
    raw_cod = _nonnegative_or_nan(weather.get("cloud_optical_depth"))
    if math.isfinite(raw_cod):
        cloud_optical_thickness = -math.expm1(-raw_cod / 5.0)
    condensate_proxy = _normalize_fraction(weather.get("condensate_proxy"))
    humidity_250 = _normalize_fraction(weather.get("humidity_250"))
    if not math.isfinite(cloud_optical_thickness):
        cloud_optical_thickness = _hybrid_optical_thickness(
            condensate_proxy,
            humidity_250,
            cirrus_coverage=cirrus_coverage,
        )

    raw_tau = raw_cod
    # Legacy normalized GOES COD can be inverted except at saturation. GFS
    # condensate and RH are proxies, not measured column optical depths.
    tau = raw_tau
    if not math.isfinite(tau) and math.isfinite(cloud_optical_thickness):
        scale = 1.0 if math.isfinite(condensate_proxy) or not has_supplied_thickness else 5.0
        tau = -scale * math.log(max(1e-12, 1.0 - cloud_optical_thickness))
    mu = max(0.05, math.sin(math.radians(max(0.0, min(90.0, source_elevation))))) if math.isfinite(source_elevation) else 0.05
    thin_cirrus = compute_thin_cirrus(cirrus_coverage, tau, source_mu=mu)
    low = _normalize_fraction(weather.get("cloud_cover_low"))
    mid = _normalize_fraction(weather.get("cloud_cover_mid"))
    total = _normalize_fraction(weather.get("cloud_cover_total"))
    # When layers are missing, total minus high cover is only a lower bound
    # on lower-cloud cover; never relabel total cloud as cirrus.
    path_low = _normalize_fraction(weather.get("source_cloud_cover_low", low))
    path_mid = _normalize_fraction(weather.get("source_cloud_cover_mid", mid))
    gap = math.prod(1.0 - f for f in (path_low, path_mid) if math.isfinite(f))
    if not all(math.isfinite(f) for f in (path_low, path_mid)) and math.isfinite(total) and math.isfinite(cirrus_coverage):
        gap = min(gap, 1.0 - max(0.0, total - cirrus_coverage))
    path_tau = _nonnegative_or_nan(weather.get("source_cloud_optical_depth", tau))
    transmission = math.exp(-path_tau / mu) if math.isfinite(path_tau) else 1.0
    aerosol = _nonnegative_or_nan(weather.get("aerosol_optical_depth"))
    ice_cloud_fraction = _normalize_fraction(weather.get("ice_cloud_fraction"))
    source_visibility = _sigmoid(
        source_elevation,
        k=TWILIGHT_VISIBILITY_SIGMOID_K,
        x0=TWILIGHT_VISIBILITY_SIGMOID_X0,
    )
    vertical_velocity_variance = _normalize_fraction(weather.get("vertical_velocity_variance"))
    wind_shear_250 = _nonnegative_or_nan(weather.get("wind_shear_250"))
    ice_300mb = _normalize_fraction(weather.get("ice_300mb"))
    ice_250mb = _normalize_fraction(weather.get("ice_250mb"))
    ice_200mb = _normalize_fraction(weather.get("ice_200mb"))
    wind_stability = compute_wind_stability(
        wind_shear_250,
        vertical_velocity_variance=vertical_velocity_variance,
    )
    ri = _coerce_float(weather.get("richardson_number"))
    alignment = compute_plate_alignment(wind_shear_250, vertical_velocity_variance=vertical_velocity_variance)
    if math.isfinite(ri):
        alignment = _clamp_unit_interval(ri / 0.25)
        wind_stability = alignment
    is_lunar = illumination.strip().lower() == "lunar"
    solar_elevation = source_elevation
    solar_azimuth = source_azimuth
    moon_elevation = math.nan
    moon_azimuth = math.nan
    moon_phase = math.nan
    moon_visible = math.nan
    moon_illuminance = math.nan
    moon_airmass = math.nan
    sky_darkness = _compute_sky_darkness(solar_elevation)
    brightness_factor = 1.0

    if is_lunar:
        solar_elevation = _coerce_float((solar or {}).get("elevation"))
        solar_azimuth = _coerce_float((solar or {}).get("azimuth"))
        moon_elevation = source_elevation
        moon_azimuth = source_azimuth
        moon_phase = _normalize_fraction(source.get("phase"))
        moon_visible = source_visibility
        moon_illuminance = _normalize_fraction(source.get("illuminance"))
        if not math.isfinite(moon_illuminance):
            moon_illuminance = relative_moonlight(moon_phase) if math.isfinite(moon_phase) else 0.0
        sky_darkness = _compute_sky_darkness(solar_elevation)
        if "airmass" in source and math.isfinite(moon_elevation):
            moon_airmass = optical_airmass(max(0.0, moon_elevation))
        extinction = math.exp(-0.921 * 0.18 * max(0.0, moon_airmass - 1.0))
        if math.isfinite(aerosol):
            extinction *= math.exp(-aerosol / mu)
        brightness_factor = moon_illuminance * sky_darkness * extinction
        source_visibility = moon_visible

    classified_layers = (
        classify_clouds(weather, weather) if weather.get("goes_timestamp") or weather.get("metar_raw") else []
    )
    cirriform = max((layer.confidence for layer in classified_layers if layer.code in {"Ci", "Cs", "Cc"}), default=0.0)
    convective = max((layer.confidence for layer in classified_layers if layer.code in {"Cu", "Cb"}), default=0.0)

    ice_phase = _normalize_fraction(weather.get("ice_phase"))
    temperature = _coerce_float(weather.get("temp_250"))
    if not math.isfinite(ice_phase):
        ice_phase = _normalize_fraction(weather.get("ice_cloud_fraction"))
        amounts = [v for v in (ice_200mb, ice_250mb, ice_300mb) if math.isfinite(v)]
        if not math.isfinite(ice_phase):
            ice_phase = _clamp_unit_interval(-temperature / 38.0) if math.isfinite(temperature) else (0.5 if math.isfinite(cirrus_coverage) else math.nan)
            if not math.isfinite(temperature) and cirriform > 0 and math.isfinite(ice_phase):
                ice_phase = max(ice_phase, cirriform)
        if amounts and max(amounts) == 0.0 and not math.isfinite(raw_tau):
            ice_phase = 0.0
    grid = weather.get("total_cloud_cover_grid")
    if grid is None or (hasattr(grid, "__len__") and len(grid) == 0):
        grid = weather.get("cloud_cover_grid", weather.get("cloud_variability"))
    features = {
        "cirrus_coverage": cirrus_coverage,
        "cloud_cover_total": _normalize_fraction(weather.get("cloud_cover_total")),
        "cloud_optical_thickness": cloud_optical_thickness,
        "condensate_proxy": condensate_proxy,
        "temp_250": _coerce_float(weather.get("temp_250")),
        "humidity_250": humidity_250,
        "ice_cloud_fraction": ice_cloud_fraction,
        "ice_300mb": ice_300mb,
        "ice_250mb": ice_250mb,
        "ice_200mb": ice_200mb,
        "wind_shear_250": wind_shear_250,
        "vertical_velocity_variance": vertical_velocity_variance,
        "source_elevation": source_elevation,
        "source_azimuth": source_azimuth,
        "source_visible": source_visibility,
        "brightness_factor": brightness_factor,
        "is_lunar": 1.0 if is_lunar else 0.0,
        "solar_elevation": solar_elevation,
        "solar_azimuth": solar_azimuth,
        "sun_visible": source_visibility if not is_lunar else _sigmoid(solar_elevation, k=TWILIGHT_VISIBILITY_SIGMOID_K, x0=TWILIGHT_VISIBILITY_SIGMOID_X0),
        "sun_visibility": source_visibility if not is_lunar else _sigmoid(solar_elevation, k=TWILIGHT_VISIBILITY_SIGMOID_K, x0=TWILIGHT_VISIBILITY_SIGMOID_X0),
        "moon_elevation": moon_elevation,
        "moon_azimuth": moon_azimuth,
        "moon_phase": moon_phase,
        "moon_visible": moon_visible,
        "moon_illuminance": moon_illuminance,
        "moon_airmass": moon_airmass,
        "sky_darkness": sky_darkness,
        "precipitation": _nonnegative_or_nan(weather.get("precipitation")),
        "surface_visibility": _nonnegative_or_nan(weather.get("surface_visibility")),
        "fog_presence": _normalize_fraction(weather.get("fog_presence")),
        "fog_patchy": _normalize_fraction(weather.get("fog_patchy")),
        "ice_crystals_surface": _normalize_fraction(weather.get("ice_crystals_surface")),
        "aerosol_optical_depth": aerosol,
        "cloud_particle_size_um": _nonnegative_or_nan(weather.get("cloud_particle_size_um")),
        "cloud_particle_size_cv": _nonnegative_or_nan(weather.get("cloud_particle_size_cv")),
        "cirriform_cloud_evidence": cirriform,
        "convective_cloud_evidence": convective,
        "cloud_advection_minutes": _nonnegative_or_nan(weather.get("cloud_advection_minutes")),
        "source_cloud_cover_low": path_low,
        "source_cloud_cover_mid": path_mid,
        "source_cloud_optical_depth": path_tau,
        "source_path_samples": _nonnegative_or_nan(weather.get("source_path_samples")),

        "thin_cirrus": thin_cirrus,
        "ice_presence": ice_phase,  # compatibility alias; now phase, not amount
        "ice_phase": ice_phase,
        "cloud_optical_depth": raw_tau,
        "optical_depth_proxy": tau,
        "cloud_cover_low": low,
        "cloud_cover_mid": mid,
        "source_gap": gap,
        "source_transmission": transmission,
        "column_alignment": wind_stability,
        "plate_alignment": alignment,
        "richardson_number": ri,
        "wind_spread_250": wind_shear_250,
        "wind_stability": wind_stability,
        "cloud_variability": compute_cloud_variability(
            grid
        ),
    }
    return features


def _coerce_float(value: object) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _normalize_fraction(value: object) -> float:
    coerced_value = _coerce_float(value)
    if not math.isfinite(coerced_value):
        return math.nan
    if coerced_value > 1.0:
        coerced_value /= 100.0
    return _clamp_unit_interval(coerced_value)


def _clamp_unit_interval(value: float) -> float:
    return max(0.0, min(1.0, value))


def _nonnegative_or_nan(value: object) -> float:
    coerced_value = _coerce_float(value)
    if not math.isfinite(coerced_value):
        return math.nan
    return max(0.0, coerced_value)


def _sigmoid(x: float, *, k: float, x0: float) -> float:
    if not math.isfinite(x) or not math.isfinite(k) or not math.isfinite(x0):
        return 0.0
    exponent = k * (x - x0)
    if exponent >= 0.0:
        return 1.0 / (1.0 + math.exp(-exponent))
    exp_value = math.exp(exponent)
    return exp_value / (1.0 + exp_value)


def _compute_sky_darkness(solar_elevation: float) -> float:
    if not math.isfinite(solar_elevation):
        return 0.0
    if solar_elevation <= -18.0:
        return 1.0
    if solar_elevation >= -6.0:
        return 0.0
    return _clamp_unit_interval((-6.0 - solar_elevation) / 12.0)


def _hybrid_optical_thickness(
    condensate_proxy: float,
    humidity_250: float,
    *,
    cirrus_coverage: float,
) -> float:
    if math.isfinite(condensate_proxy) or math.isfinite(humidity_250):
        weighted_sum = 0.0
        total_weight = 0.0
        if math.isfinite(condensate_proxy):
            weighted_sum += OPTICAL_THICKNESS_CONDENSATE_WEIGHT * _clamp_unit_interval(condensate_proxy)
            total_weight += OPTICAL_THICKNESS_CONDENSATE_WEIGHT
        if math.isfinite(humidity_250):
            weighted_sum += OPTICAL_THICKNESS_HUMIDITY_WEIGHT * _clamp_unit_interval(humidity_250)
            total_weight += OPTICAL_THICKNESS_HUMIDITY_WEIGHT
        if total_weight > 0.0:
            return _clamp_unit_interval(weighted_sum / total_weight)

    if math.isfinite(cirrus_coverage):
        return _clamp_unit_interval(cirrus_coverage * OPTICAL_THICKNESS_CIRRUS_FALLBACK_SCALE)
    return math.nan

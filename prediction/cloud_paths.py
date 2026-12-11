"""Project recent satellite cloud cover along winds and the illumination path."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from datetime import datetime, timezone

EARTH_RADIUS_KM = 6371.0
MAX_SCAN_AGE_SECONDS = 45 * 60
MAX_ADVECTION_LEAD_SECONDS = 60 * 60
MAX_ADVECTED_SCAN_AGE_SECONDS = 90 * 60
MAX_RAY_DISTANCE_KM = 150.0
LAYER_HEIGHTS_M = {"low": (0.0, 3048.0), "mid": (3048.0, 5486.4)}
HIGH_FIELDS = (
    "cloud_cover_grid", "cloud_optical_depth", "cloud_optical_thickness",
    "goes_cloud_top_m", "ice_phase", "cloud_particle_size_um", "cloud_particle_size_cv",
)


def project_cloud_evidence(
    weather: dict[str, object],
    latitude: float,
    longitude: float,
    target_time: datetime,
    prediction_time: datetime,
    source: Mapping[str, float],
    load_weather: Callable[[float, float], dict[str, object]],
    *,
    trace_source_path: bool,
) -> dict[str, object]:
    stamp = weather.get("goes_timestamp")
    try:
        scan_time = datetime.strptime(str(stamp), "%Y%m%d %H%M%Sz").replace(tzinfo=timezone.utc)
    except ValueError:
        return weather
    scan_age = (prediction_time - scan_time).total_seconds()
    if not 0 <= scan_age <= MAX_SCAN_AGE_SECONDS:
        return weather

    lead = (target_time - prediction_time).total_seconds()
    advection_seconds = 0.0
    if 0 < lead <= MAX_ADVECTION_LEAD_SECONDS and scan_age + lead <= MAX_ADVECTED_SCAN_AGE_SECONDS:
        advection_seconds = scan_age + lead
    projected = dict(weather)
    advection_updates = 0
    traced_layers = 0
    observer_height = _number(weather.get("surface_height_m"))
    elevation = source["elevation"]
    azimuth = source["azimuth"]

    def sample(east: float, north: float) -> Mapping[str, object]:
        if math.hypot(east, north) < 0.5:
            return weather
        lat, lon = _destination(latitude, longitude, east, north)
        candidate = load_weather(lat, lon)
        return candidate if candidate.get("goes_timestamp") == stamp else {}

    for band in ("low", "mid", "high"):
        observed_key = f"goes_cloud_cover_{band}"
        if not math.isfinite(_number(weather.get(observed_key))):
            continue

        u, v = (_number(weather.get(f"wind_{component}_{band}")) for component in ("u", "v"))
        east = north = 0.0
        if advection_seconds and math.isfinite(u) and math.isfinite(v) and math.hypot(u, v) <= 120:
            east = -u * advection_seconds / 1000
            north = -v * advection_seconds / 1000
            if math.hypot(east, north) >= 0.5:
                upwind = sample(east, north)
                cover = _number(upwind.get(observed_key))
                if math.isfinite(cover):
                    projected[f"cloud_cover_{band}"] = cover
                    advection_updates += 1
                    if band == "high":
                        for key in HIGH_FIELDS:
                            projected[key] = upwind.get(key)

        if not trace_source_path or not (0 < elevation < 90) or not math.isfinite(observer_height):
            continue
        if band in LAYER_HEIGHTS_M:
            bottom, top = LAYER_HEIGHTS_M[band]
            if observer_height >= top:
                projected[f"source_cloud_cover_{band}"] = 0.0
                continue
            height = (max(observer_height, bottom) + top) / 2
        else:
            height = _number(projected.get("goes_cloud_top_m"))
        distance = _ray_distance(elevation, (height - observer_height) / 1000)
        if not 0.5 <= distance <= MAX_RAY_DISTANCE_KM:
            continue
        ray = math.radians(azimuth)
        along_path = sample(east + distance * math.sin(ray), north + distance * math.cos(ray))
        if band in LAYER_HEIGHTS_M:
            cover = _number(along_path.get(observed_key))
            if math.isfinite(cover):
                projected[f"source_cloud_cover_{band}"] = cover
                traced_layers += 1
        else:
            depth = _number(along_path.get("cloud_optical_depth"))
            sampled_height = _number(along_path.get("goes_cloud_top_m"))
            if math.isfinite(depth) and abs(sampled_height - height) <= 2000:
                projected["source_cloud_optical_depth"] = depth
                traced_layers += 1

    if advection_updates:
        projected["cloud_advection_minutes"] = advection_seconds / 60
        bands = [_number(projected.get(f"cloud_cover_{band}")) for band in ("low", "mid", "high")]
        if all(math.isfinite(value) for value in bands):
            projected["cloud_cover_total"] = 1 - math.prod(1 - value for value in bands)
    if traced_layers:
        projected["source_path_samples"] = traced_layers
    return projected


def _ray_distance(elevation: float, height_km: float) -> float:
    """Great-circle distance to the intersection of a ray and a height shell."""
    if not math.isfinite(height_km) or height_km <= 0:
        return math.nan
    elevation = math.radians(elevation)
    radial = EARTH_RADIUS_KM * math.sin(elevation)
    delta = height_km * (2 * EARTH_RADIUS_KM + height_km)
    path = delta / (math.sqrt(radial**2 + delta) + radial)
    return EARTH_RADIUS_KM * math.atan2(
        path * math.cos(elevation), EARTH_RADIUS_KM + path * math.sin(elevation),
    )


def _destination(latitude: float, longitude: float, east: float, north: float) -> tuple[float, float]:
    bearing = math.atan2(east, north)
    distance = math.hypot(east, north) / EARTH_RADIUS_KM
    latitude, longitude = math.radians(latitude), math.radians(longitude)
    new_lat = math.asin(
        math.sin(latitude) * math.cos(distance) + math.cos(latitude) * math.sin(distance) * math.cos(bearing),
    )
    new_lon = longitude + math.atan2(
        math.sin(bearing) * math.sin(distance) * math.cos(latitude),
        math.cos(distance) - math.sin(latitude) * math.sin(new_lat),
    )
    return math.degrees(new_lat), (math.degrees(new_lon) + 180) % 360 - 180


def _number(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan

"""Weather ingestion for atmospheric optics prediction."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from statistics import mean, median, multimode, pstdev
from threading import Lock
from typing import Iterable

import requests

from clouds.metar import parse_metar
from clouds.constants import COVERAGE_FRACTION_BY_NAME, FEET_TO_METERS
from interfaces.parameters import normalize_time_offsets

LOGGER = logging.getLogger(__name__)
GOES_READ_LOCK = Lock()
GOES_DOWNLOAD_LOCK = Lock()
PROJECT_ROOT = Path(__file__).resolve().parents[1]

NOMADS_GFS_URL = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
NWS_API_BASE_URL = "https://api.weather.gov"
AWC_METAR_URL = "https://aviationweather.gov/api/data/metar"
NWS_USER_AGENT = "atmospheric-optics-predictor/1.0 (local development)"
REQUEST_TIMEOUT_SECONDS = 20
NETWORK_RETRIES = 2
GRID_BUFFER_DEGREES = 0.125
MAX_CYCLE_LOOKBACKS = 4
MAX_OBS_STATIONS = 5
METAR_MAX_AGE = timedelta(hours=2)
METAR_HIGH_CLOUD_BASE_FEET = 18000.0
GOES_PRODUCT_PREFIX = "ABI-L2-CCLC"
GOES_CLOUD_DEPTH_PRODUCT_PREFIX = "ABI-L2-CODC"
GOES_MAX_SCAN_AGE = timedelta(minutes=45)
FORECAST_CACHE_RETENTION_HOURS = 3
OBSERVED_CACHE_RETENTION_HOURS = 3
GOES_EAST_BUCKETS = ("noaa-goes19", "noaa-goes16")
GOES_WEST_BUCKETS = ("noaa-goes18",)
# CCL flight levels are above mean sea level. Layer fractions are stored as percent.
GOES_LOW_CLOUD_VARIABLES = ("CF1", "CF2")  # surface to 10,000 ft
GOES_MID_CLOUD_VARIABLES = ("CF3",)        # 10,000 to 18,000 ft
GOES_HIGH_CLOUD_VARIABLES = ("CF4", "CF5") # 18,000 ft to top of atmosphere
GOES_CLOUD_DEPTH_VARIABLE = "COD"
GOES_PRODUCT_FIELDS = {
    "ABI-L2-ACTPC": ("Phase", "goes_phase_code", 0, 4, 1),
    "ABI-L2-ACHAC": ("HT", "goes_cloud_top_m", 0, 25_000, None),
    "ABI-L2-CPSC": ("CPS", "cloud_particle_size_um", 0, 200, 4),
    "ABI-L2-AODC": ("AOD", "aerosol_optical_depth", 0, 5, None),
}
MISSING_VALUE = math.nan
DEFAULT_DOWNLOAD_DIR = PROJECT_ROOT / "data_cache" / "noaa_gfs"
DEFAULT_OBS_DOWNLOAD_DIR = PROJECT_ROOT / "data_cache" / "nws_observations"
WEATHER_MODES = ("forecast", "observed")
WEATHER_KEYS = (
    "temp_250",
    "humidity_250",
    "cloud_cover_high",
    "precipitation",
)
UPPER_AIR_FIELD_KEYS = (
    "condensate_proxy",
    "ice_cloud_fraction",
    "ice_300mb",
    "ice_250mb",
    "ice_200mb",
    "wind_shear_250",
    "vertical_velocity_variance",
    "wind_spread_250",
    "richardson_number",
    "wind_u_low", "wind_v_low",
    "wind_u_mid", "wind_v_mid",
    "wind_u_high", "wind_v_high",
)
FORECAST_NEIGHBORHOOD_LIMIT = 9
GFS_CLOUD_CONDENSATE_SCALE = 1.0e-4
GFS_ICE_MIXING_RATIO_SCALE = 1.0e-4
GFS_WIND_SHEAR_SCALE = 20.0
GFS_VERTICAL_VELOCITY_STDDEV_SCALE = 0.5
GOES_CLOUD_OPTICAL_DEPTH_SCALE = 5.0
WGRIB2_FALLBACKS = (
    "/home/celaeno/usr/bin/wgrib2",
    "/usr/local/bin/wgrib2",
    "/usr/bin/wgrib2",
)
GOES_START_TIME_PATTERN = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})\d_")
GOES_CREATED_TIME_PATTERN = re.compile(r"_c(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})\d\.nc$")
METAR_REPORT_TIME_PATTERN = re.compile(r"\b(\d{2})(\d{2})(\d{2})Z\b")
FORECAST_CACHE_ARTIFACT_PATTERN = re.compile(
    r"^gfs_(\d{8})_t(\d{2})z_f(\d{3})_lat[^_]+_lon[^.]+\.(?:grib2|csv)$"
)


@dataclass(frozen=True)
class GfsRequest:
    cycle_date: str
    cycle_hour: int
    forecast_hour: int


@dataclass(frozen=True)
class GribRecord:
    init_time: str
    valid_time: str
    variable: str
    level: str
    longitude: float
    latitude: float
    value: float


@dataclass(frozen=True)
class MetarObservation:
    station_identifier: str
    raw_record: dict[str, object]
    precipitation: float
    high_cloud_cover: float
    timestamp: str
    surface_visibility: float = MISSING_VALUE
    fog_presence: float = MISSING_VALUE


@dataclass(frozen=True)
class GoesObservation:
    bucket: str
    key: str
    high_cloud_cover: float
    cloud_cover_grid: tuple[float, ...] = ()
    cloud_optical_thickness: float = MISSING_VALUE
    downloaded_path: Path | None = None
    timestamp: str = ""
    total_cloud_cover: float = MISSING_VALUE
    total_cloud_cover_grid: tuple[float, ...] = ()
    cloud_optical_depth: float = MISSING_VALUE
    cloud_cover_low: float = MISSING_VALUE
    cloud_cover_mid: float = MISSING_VALUE
    product_fields: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceAttribution:
    name: str
    timestamp: str


@dataclass(frozen=True)
class WeatherSnapshot:
    weather: dict[str, object]
    sources: tuple[SourceAttribution, ...]


class WeatherDataUnavailable(RuntimeError):
    """Raised when the required weather inputs cannot be loaded or parsed."""


GOES_OBSERVATION_ERRORS = (
    WeatherDataUnavailable,
    requests.RequestException,
    RuntimeError,
    OSError,
    ValueError,
)
FORECAST_FALLBACK_ERRORS = (
    WeatherDataUnavailable,
    requests.RequestException,
    ValueError,
)


def get_weather(
    lat: float,
    lon: float,
    mode: str = "forecast",
    keep_downloaded_files: bool = False,
    download_dir: str | Path | None = None,
    at_time: datetime | None = None,
) -> dict[str, object]:
    """Return a Phase 1 weather snapshot for the supplied coordinates.

    Returned values are normalized for the downstream prediction steps:
    - ``temp_250`` is converted to Celsius
    - ``humidity_250`` remains relative humidity percent
    - ``cloud_cover_high`` is normalized to a 0-1 fraction
    - ``precipitation`` is a liquid rain rate in millimeters per hour or a METAR intensity proxy
    """

    return get_weather_snapshot(
        lat,
        lon,
        mode=mode,
        keep_downloaded_files=keep_downloaded_files,
        download_dir=download_dir,
        at_time=at_time,
    ).weather


def get_weather_snapshot(
    lat: float,
    lon: float,
    mode: str = "forecast",
    keep_downloaded_files: bool = False,
    download_dir: str | Path | None = None,
    at_time: datetime | None = None,
) -> WeatherSnapshot:
    """Return the weather payload along with the source feeds that supplied it."""

    _validate_coordinates(lat, lon)
    normalized_mode = _normalize_mode(mode)

    if normalized_mode == "forecast":
        _resolve_wgrib2()
        snapshot = _get_forecast_snapshot(
            lat,
            lon,
            keep_downloaded_files=keep_downloaded_files,
            download_dir=download_dir,
            at_time=at_time,
        )
        if os.getenv("ATMOSPHERIC_OPTICS_REGIONAL_WEATHER") == "1":
            from weather_sources.regional import hrrr_snapshot

            now = datetime.now(timezone.utc)
            regional = hrrr_snapshot(lat, lon, _resolve_snapshot_time(at_time, default=now), now)
            if regional is not None:
                return WeatherSnapshot({**snapshot.weather, **regional.weather}, snapshot.sources + regional.sources)
        return snapshot
    snapshot = _get_observed_snapshot(
        lat,
        lon,
        keep_downloaded_files=keep_downloaded_files,
        download_dir=download_dir,
        at_time=at_time,
    )
    if os.getenv("ATMOSPHERIC_OPTICS_REGIONAL_WEATHER") == "1":
        from weather_sources.regional import mrms_rain

        now = datetime.now(timezone.utc)
        rain = mrms_rain(lat, lon, _resolve_snapshot_time(at_time, default=now))
        if rain is not None:
            rate, timestamp = rain
            return WeatherSnapshot(
                {**snapshot.weather, "precipitation": rate, "rain_phase_confirmed": float(rate > 0)},
                snapshot.sources + (SourceAttribution("mrms", timestamp),),
            )
    return snapshot


def _get_forecast_weather(
    lat: float,
    lon: float,
    keep_downloaded_files: bool = False,
    download_dir: str | Path | None = None,
    at_time: datetime | None = None,
) -> dict[str, object]:
    return _get_forecast_snapshot(
        lat,
        lon,
        keep_downloaded_files=keep_downloaded_files,
        download_dir=download_dir,
        at_time=at_time,
    ).weather


def _get_forecast_snapshot(
    lat: float,
    lon: float,
    keep_downloaded_files: bool = False,
    download_dir: str | Path | None = None,
    at_time: datetime | None = None,
) -> WeatherSnapshot:
    lat = round(lat, 4)
    lon = round(lon, 4)
    reference_time = datetime.now(timezone.utc)
    target_time = _resolve_snapshot_time(at_time, default=reference_time)
    resolved_download_dir = _resolve_download_dir(
        keep_downloaded_files=keep_downloaded_files,
        download_dir=download_dir,
        default_dir=DEFAULT_DOWNLOAD_DIR,
    )
    failures: list[tuple[GfsRequest, str]] = []

    for request_info in _build_request_candidates(reference_time, target_time=target_time):
        try:
            weather = _fetch_weather_for_request(
                lat,
                lon,
                request_info.cycle_date,
                request_info.cycle_hour,
                request_info.forecast_hour,
                keep_downloaded_files=resolved_download_dir is not None,
                download_dir=resolved_download_dir,
            )
            LOGGER.info(
                "Loaded NOAA GFS weather for lat=%s lon=%s using cycle %s %02dz f%03d",
                lat,
                lon,
                request_info.cycle_date,
                request_info.cycle_hour,
                request_info.forecast_hour,
            )
            return WeatherSnapshot(
                weather=weather,
                sources=(
                    SourceAttribution(
                        name="gfs",
                        timestamp=_format_gfs_source_timestamp(request_info),
                    ),
                ),
            )
        except WeatherDataUnavailable as exc:
            failures.append((request_info, str(exc)))
            LOGGER.debug(
                "Skipping NOAA GFS cycle for lat=%s lon=%s from cycle %s %02dz f%03d: %s",
                lat,
                lon,
                request_info.cycle_date,
                request_info.cycle_hour,
                request_info.forecast_hour,
                exc,
            )

    if failures:
        last_request, last_error = failures[-1]
        LOGGER.warning(
            "Unable to load NOAA GFS weather for lat=%s lon=%s after %d attempts; last tried cycle %s %02dz f%03d: %s",
            lat,
            lon,
            len(failures),
            last_request.cycle_date,
            last_request.cycle_hour,
            last_request.forecast_hour,
            last_error,
        )

    return WeatherSnapshot(weather=_missing_weather_payload(), sources=())


def _get_observed_weather(
    lat: float,
    lon: float,
    keep_downloaded_files: bool = False,
    download_dir: str | Path | None = None,
    at_time: datetime | None = None,
) -> dict[str, object]:
    return _get_observed_snapshot(
        lat,
        lon,
        keep_downloaded_files=keep_downloaded_files,
        download_dir=download_dir,
        at_time=at_time,
    ).weather


def _get_observed_snapshot(
    lat: float,
    lon: float,
    keep_downloaded_files: bool = False,
    download_dir: str | Path | None = None,
    at_time: datetime | None = None,
) -> WeatherSnapshot:
    lat = round(lat, 4)
    lon = round(lon, 4)
    reference = datetime.now(timezone.utc)
    observation_time = min(reference, _resolve_snapshot_time(at_time, default=reference))
    resolved_download_dir = _resolve_download_dir(
        keep_downloaded_files=keep_downloaded_files,
        download_dir=download_dir,
        default_dir=DEFAULT_OBS_DOWNLOAD_DIR,
    )

    try:
        points_data = _request_nws_json(f"{NWS_API_BASE_URL}/points/{lat},{lon}")
        stations_url = points_data["properties"]["observationStations"]
        stations_data = _request_nws_json(stations_url)
    except (KeyError, TypeError, WeatherDataUnavailable, requests.RequestException, ValueError) as exc:
        LOGGER.warning(
            "Unable to resolve nearby observation stations for lat=%s lon=%s: %s",
            lat,
            lon,
            exc,
        )
        points_data = {}
        stations_data = {}

    station_feature: dict[str, object] = {"properties": {"stationIdentifier": "unknown"}}
    metar_observation = MetarObservation(
        station_identifier="unknown",
        raw_record={},
        precipitation=MISSING_VALUE,
        high_cloud_cover=MISSING_VALUE,
        timestamp="",
    )
    try:
        if stations_data:
            station_feature, metar_observation = _select_best_metar_station(stations_data, at_time=observation_time)
    except (WeatherDataUnavailable, requests.RequestException, ValueError) as exc:
        LOGGER.warning(
            "Unable to load METAR observations for lat=%s lon=%s: %s",
            lat,
            lon,
            exc,
        )

    try:
        goes_observation = _get_goes_observation(
            lat,
            lon,
            download_dir=resolved_download_dir,
            at_time=observation_time,
        )
    except GOES_OBSERVATION_ERRORS as exc:
        LOGGER.warning(
            "Unable to load GOES observations for lat=%s lon=%s: %s",
            lat,
            lon,
            exc,
        )
        goes_observation = GoesObservation(
            bucket="",
            key="",
            high_cloud_cover=MISSING_VALUE,
            downloaded_path=None,
            timestamp="",
        )

    forecast_fallback: WeatherSnapshot | None = None
    try:
        forecast_fallback = _get_forecast_snapshot(lat, lon, at_time=at_time)
    except FORECAST_FALLBACK_ERRORS as exc:
        LOGGER.warning(
            "Unable to load GFS fallback for observed weather at lat=%s lon=%s: %s",
            lat,
            lon,
            exc,
        )

    try:
        weather = _compose_observed_weather(
            metar_observation=metar_observation,
            goes_observation=goes_observation,
            forecast_fallback=forecast_fallback,
        )

        if resolved_download_dir is not None:
            _persist_observed_files(
                points_data=points_data,
                stations_data=stations_data,
                station_feature=station_feature,
                metar_observation=metar_observation,
                goes_observation=goes_observation,
                lat=lat,
                lon=lon,
                download_dir=resolved_download_dir,
            )

        station_identifier = metar_observation.station_identifier
        LOGGER.info(
            "Loaded observed weather for lat=%s lon=%s using METAR station %s and GOES bucket %s",
            lat,
            lon,
            station_identifier,
            goes_observation.bucket or "unavailable",
        )
        return WeatherSnapshot(
            weather=weather,
            sources=_collect_observed_sources(
                metar_observation=metar_observation,
                goes_observation=goes_observation,
                forecast_fallback=forecast_fallback,
            ),
        )
    except (KeyError, TypeError, WeatherDataUnavailable, requests.RequestException, ValueError) as exc:
        LOGGER.warning(
            "Unable to load observed weather for lat=%s lon=%s: %s",
            lat,
            lon,
            exc,
        )
        return WeatherSnapshot(weather=_missing_weather_payload(), sources=())


def _validate_coordinates(lat: float, lon: float) -> None:
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"Latitude must be between -90 and 90. Received {lat}.")
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"Longitude must be between -180 and 180. Received {lon}.")


def _build_request_candidates(now: datetime, target_time: datetime | None = None) -> list[GfsRequest]:
    reference_time = now.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    forecast_target_time = _resolve_snapshot_time(target_time, default=reference_time).replace(
        minute=0,
        second=0,
        microsecond=0,
    )
    latest_cycle_hour = (reference_time.hour // 6) * 6
    latest_cycle = reference_time.replace(hour=latest_cycle_hour)

    requests_to_try: list[GfsRequest] = []
    for lookback in range(MAX_CYCLE_LOOKBACKS + 1):
        cycle_time = latest_cycle - timedelta(hours=6 * lookback)
        forecast_hour = int((forecast_target_time - cycle_time).total_seconds() // 3600)
        if forecast_hour < 0:
            continue

        requests_to_try.append(
            GfsRequest(
                cycle_date=cycle_time.strftime("%Y%m%d"),
                cycle_hour=cycle_time.hour,
                forecast_hour=forecast_hour,
            )
        )

    return requests_to_try


def _normalize_mode(mode: str) -> str:
    normalized_mode = mode.strip().lower()
    if normalized_mode not in WEATHER_MODES:
        raise ValueError(
            f"Unsupported weather mode: {mode}. Expected one of {', '.join(WEATHER_MODES)}."
        )
    return normalized_mode


def _compose_observed_weather(
    metar_observation: MetarObservation,
    goes_observation: GoesObservation,
    forecast_fallback: WeatherSnapshot | None = None,
) -> dict[str, object]:
    weather = {
        "temp_250": MISSING_VALUE,
        "humidity_250": MISSING_VALUE,
        "cloud_cover_high": goes_observation.high_cloud_cover,
        "cloud_cover_total": goes_observation.total_cloud_cover,
        "total_cloud_cover_grid": list(goes_observation.total_cloud_cover_grid),
        "precipitation": metar_observation.precipitation,
        "surface_visibility": metar_observation.surface_visibility,
        "fog_presence": metar_observation.fog_presence,
        "fog_patchy": _extract_metar_patchy_fog(metar_observation.raw_record),
        "ice_crystals_surface": _extract_metar_ice_crystals(metar_observation.raw_record),
        "cloud_optical_thickness": goes_observation.cloud_optical_thickness,
        "cloud_optical_depth": goes_observation.cloud_optical_depth,
        "cloud_cover_low": goes_observation.cloud_cover_low,
        "cloud_cover_mid": goes_observation.cloud_cover_mid,
        "cloud_cover_grid": list(goes_observation.cloud_cover_grid),
        "metar_station": metar_observation.station_identifier,
        "metar_raw": metar_observation.raw_record,
        "metar_timestamp": metar_observation.timestamp,
        "goes_cloud_cover": goes_observation.high_cloud_cover,
        "goes_cloud_cover_kind": "high" if math.isfinite(goes_observation.high_cloud_cover) else "",
        "goes_altitude_category": "high" if math.isfinite(goes_observation.high_cloud_cover) else "",
        "goes_cloud_cover_grid": list(goes_observation.cloud_cover_grid),
        "goes_cloud_optical_thickness": goes_observation.cloud_optical_thickness,
        "goes_timestamp": goes_observation.timestamp,
        "goes_cloud_cover_high": goes_observation.high_cloud_cover,
        "goes_cloud_cover_low": goes_observation.cloud_cover_low,
        "goes_cloud_cover_mid": goes_observation.cloud_cover_mid,
        "goes_cloud_cover_total": goes_observation.total_cloud_cover,
        **goes_observation.product_fields,
        "condensate_proxy": MISSING_VALUE,
        "ice_cloud_fraction": MISSING_VALUE,
        "ice_300mb": MISSING_VALUE,
        "ice_250mb": MISSING_VALUE,
        "ice_200mb": MISSING_VALUE,
        "wind_shear_250": MISSING_VALUE,
        "vertical_velocity_variance": MISSING_VALUE,
    }

    phase_code = weather.get("goes_phase_code")
    cloud_top_m = _float_or_nan(weather.get("goes_cloud_top_m"))
    phase = {1: "liquid", 2: "liquid", 3: "mixed", 4: "ice"}.get(phase_code)
    if phase is not None:
        weather["goes_cloud_phase"] = phase
    if math.isfinite(cloud_top_m):
        band = "low" if cloud_top_m < 3048 else "mid" if cloud_top_m < 5486.4 else "high"
        estimate = weather.get(f"goes_cloud_cover_{band}", goes_observation.high_cloud_cover)
        weather["goes_altitude_category"] = band
        weather["goes_cloud_cover_kind"] = band
        weather["goes_cloud_cover"] = estimate
        if band != "high":
            weather["goes_cloud_cover_grid"] = weather["total_cloud_cover_grid"]
    if phase is not None and cloud_top_m >= METAR_HIGH_CLOUD_BASE_FEET * FEET_TO_METERS:
        weather["ice_phase"] = {"liquid": 0.0, "mixed": 0.5, "ice": 1.0}[phase]

    if not math.isfinite(weather["cloud_cover_high"]):
        weather["cloud_cover_high"] = metar_observation.high_cloud_cover
    if not math.isfinite(weather["cloud_cover_total"]):
        weather["cloud_cover_total"] = _extract_metar_total_cloud_cover(metar_observation.raw_record)

    for key, bounds in (("cloud_cover_low", (0, 10000)), ("cloud_cover_mid", (10000, METAR_HIGH_CLOUD_BASE_FEET))):
        if not math.isfinite(weather[key]):
            weather[key] = _metar_layer_cover(metar_observation.raw_record, *bounds)
    if forecast_fallback is not None:
        for key in ("cloud_cover_low", "cloud_cover_mid"):
            if not math.isfinite(weather[key]):
                weather[key] = forecast_fallback.weather.get(key, MISSING_VALUE)
        if not math.isfinite(weather["cloud_cover_total"]):
            weather["cloud_cover_total"] = forecast_fallback.weather.get("cloud_cover_total", MISSING_VALUE)
        if not _has_cloud_cover_grid(weather["total_cloud_cover_grid"]):
            weather["total_cloud_cover_grid"] = forecast_fallback.weather.get("total_cloud_cover_grid", [])
        weather["temp_250"] = forecast_fallback.weather.get("temp_250", MISSING_VALUE)
        weather["humidity_250"] = forecast_fallback.weather.get("humidity_250", MISSING_VALUE)
        if not math.isfinite(weather["cloud_cover_high"]):
            weather["cloud_cover_high"] = forecast_fallback.weather.get("cloud_cover_high", MISSING_VALUE)
        if not math.isfinite(_float_or_nan(weather["cloud_optical_thickness"])):
            weather["cloud_optical_thickness"] = forecast_fallback.weather.get(
                "cloud_optical_thickness",
                MISSING_VALUE,
            )
        if not _has_cloud_cover_grid(weather["cloud_cover_grid"]):
            weather["cloud_cover_grid"] = forecast_fallback.weather.get("cloud_cover_grid", [])
        for key in (*UPPER_AIR_FIELD_KEYS, "surface_height_m"):
            weather[key] = forecast_fallback.weather.get(key, MISSING_VALUE)

    return weather


def _collect_observed_sources(
    metar_observation: MetarObservation,
    goes_observation: GoesObservation,
    forecast_fallback: WeatherSnapshot | None,
) -> tuple[SourceAttribution, ...]:
    sources: list[SourceAttribution] = []

    goes_values = (
        goes_observation.high_cloud_cover, goes_observation.total_cloud_cover,
        goes_observation.cloud_cover_low, goes_observation.cloud_cover_mid,
        goes_observation.cloud_optical_thickness, *goes_observation.product_fields.values(),
    )
    if any(math.isfinite(value) for value in goes_values):
        sources.append(
            SourceAttribution(
                name=_goes_source_label(goes_observation.bucket),
                timestamp=goes_observation.timestamp,
            )
        )

    if forecast_fallback is not None and _has_any_weather_data(forecast_fallback.weather):
        sources.extend(forecast_fallback.sources)

    if metar_observation.raw_record:
        sources.append(
            SourceAttribution(
                name="metar",
                timestamp=metar_observation.timestamp,
            )
        )

    return tuple(source for source in sources if source.name)


def _goes_source_label(bucket: str) -> str:
    if bucket in GOES_EAST_BUCKETS:
        return "goes-east"
    if bucket in GOES_WEST_BUCKETS:
        return "goes-west"
    return "goes"


def _has_any_weather_data(weather: dict[str, object]) -> bool:
    return any(math.isfinite(_float_or_nan(weather.get(key))) for key in WEATHER_KEYS)


def _resolve_snapshot_time(at_time: datetime | None, *, default: datetime) -> datetime:
    if at_time is None:
        return default.astimezone(timezone.utc)
    if at_time.tzinfo is None:
        return at_time.replace(tzinfo=timezone.utc)
    return at_time.astimezone(timezone.utc)


def _format_gfs_source_timestamp(request_info: GfsRequest) -> str:
    return (
        f"{request_info.cycle_date} "
        f"{request_info.cycle_hour:02d}z "
        f"f{request_info.forecast_hour:03d}"
    )


def _format_compact_utc_timestamp(at_time: datetime, include_seconds: bool) -> str:
    normalized_time = at_time.astimezone(timezone.utc)
    if include_seconds:
        return normalized_time.strftime("%Y%m%d %H%M%Sz")
    return normalized_time.strftime("%Y%m%d %H%Mz")


def _goes_key_datetime(key: str, pattern: re.Pattern[str]) -> datetime | None:
    match = pattern.search(key)
    if match is None:
        return None
    try:
        return datetime.strptime("".join(match.groups()), "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _extract_goes_timestamp(key: str) -> str:
    scan_time = _goes_key_datetime(key, GOES_START_TIME_PATTERN)
    return _format_compact_utc_timestamp(scan_time, include_seconds=True) if scan_time else ""


def _extract_metar_timestamp(record: dict[str, object]) -> str:
    for field_name in ("obsTime", "observationTime", "reportTime", "receiptTime"):
        formatted = _normalize_timestamp_value(record.get(field_name), include_seconds=False)
        if formatted:
            return formatted

    raw_ob = str(record.get("rawOb", "")).upper()
    match = METAR_REPORT_TIME_PATTERN.search(raw_ob)
    if not match:
        return ""

    day, hour, minute = (int(part) for part in match.groups())
    return _format_compact_utc_timestamp(
        _resolve_metar_report_datetime(datetime.now(timezone.utc), day, hour, minute),
        include_seconds=False,
    )


def _normalize_timestamp_value(value: object, include_seconds: bool) -> str:
    if value in (None, ""):
        return ""

    if isinstance(value, (int, float)):
        epoch_value = float(value)
        if epoch_value > 1_000_000_000_000:
            epoch_value /= 1000.0
        return _format_compact_utc_timestamp(
            datetime.fromtimestamp(epoch_value, tz=timezone.utc),
            include_seconds=include_seconds,
        )

    if not isinstance(value, str):
        return ""

    stripped_value = value.strip()
    if not stripped_value:
        return ""

    if stripped_value.isdigit():
        return _normalize_timestamp_value(int(stripped_value), include_seconds=include_seconds)

    try:
        parsed_time = datetime.fromisoformat(stripped_value.replace("Z", "+00:00"))
    except ValueError:
        return ""

    if parsed_time.tzinfo is None:
        parsed_time = parsed_time.replace(tzinfo=timezone.utc)
    return _format_compact_utc_timestamp(parsed_time, include_seconds=include_seconds)


def _resolve_metar_report_datetime(now: datetime, day: int, hour: int, minute: int) -> datetime:
    candidates: list[datetime] = []
    for month_delta in (-1, 0, 1):
        year, month = _shift_year_month(now.year, now.month, month_delta)
        try:
            candidates.append(datetime(year, month, day, hour, minute, tzinfo=timezone.utc))
        except ValueError:
            continue

    if not candidates:
        raise ValueError(f"Invalid METAR report time: day={day} hour={hour} minute={minute}")

    return min(candidates, key=lambda candidate: abs(candidate - now))


def _shift_year_month(year: int, month: int, delta: int) -> tuple[int, int]:
    shifted_month = month + delta
    shifted_year = year

    while shifted_month < 1:
        shifted_month += 12
        shifted_year -= 1
    while shifted_month > 12:
        shifted_month -= 12
        shifted_year += 1

    return shifted_year, shifted_month


def _fetch_weather_for_request(
    lat: float,
    lon: float,
    cycle_date: str,
    cycle_hour: int,
    forecast_hour: int,
    keep_downloaded_files: bool = False,
    download_dir: Path | None = None,
) -> dict[str, object]:
    request_info = GfsRequest(
        cycle_date=cycle_date,
        cycle_hour=cycle_hour,
        forecast_hour=forecast_hour,
    )
    records = _download_and_parse_records(
        request_info,
        lat,
        lon,
        keep_downloaded_files=keep_downloaded_files,
        download_dir=download_dir,
    )
    weather = _extract_weather_payload(records, lat, lon)

    if all(math.isnan(_float_or_nan(weather.get(key))) for key in WEATHER_KEYS):
        raise WeatherDataUnavailable("Downloaded data did not contain the required fields.")

    return weather


def _download_and_parse_records(
    request_info: GfsRequest,
    lat: float,
    lon: float,
    keep_downloaded_files: bool = False,
    download_dir: Path | None = None,
) -> list[GribRecord]:
    params = _build_nomads_params(request_info, lat, lon)
    content = _download_gfs_subset(params)
    return _convert_grib_to_records(
        content,
        request_info,
        lat,
        lon,
        keep_downloaded_files=keep_downloaded_files,
        download_dir=download_dir,
    )


def _build_nomads_params(request_info: GfsRequest, lat: float, lon: float) -> dict[str, str]:
    nomads_lon = lon % 360.0
    left_lon = max(0.0, nomads_lon - GRID_BUFFER_DEGREES)
    right_lon = min(359.75, nomads_lon + GRID_BUFFER_DEGREES)
    top_lat = min(90.0, lat + GRID_BUFFER_DEGREES)
    bottom_lat = max(-90.0, lat - GRID_BUFFER_DEGREES)

    return {
        "file": f"gfs.t{request_info.cycle_hour:02d}z.pgrb2.0p25.f{request_info.forecast_hour:03d}",
        "dir": f"/gfs.{request_info.cycle_date}/{request_info.cycle_hour:02d}/atmos",
        "subregion": "",
        "leftlon": f"{left_lon:.3f}",
        "rightlon": f"{right_lon:.3f}",
        "toplat": f"{top_lat:.3f}",
        "bottomlat": f"{bottom_lat:.3f}",
        "lev_200_mb": "on",
        "lev_250_mb": "on",
        "lev_300_mb": "on",
        "lev_600_mb": "on",
        "lev_850_mb": "on",
        "lev_high_cloud_layer": "on",
        "lev_low_cloud_layer": "on",
        "lev_middle_cloud_layer": "on",
        "lev_entire_atmosphere": "on",
        "lev_surface": "on",
        "var_TMP": "on",
        "var_HGT": "on",
        "var_RH": "on",
        "var_HCDC": "on",
        "var_TCDC": "on",
        "var_PRATE": "on",
        "var_CRAIN": "on",
        "var_LCDC": "on",
        "var_MCDC": "on",
        "var_UGRD": "on",
        "var_VGRD": "on",
        "var_VVEL": "on",
        "var_CLWMR": "on",
        "var_ICMR": "on",
    }


def _download_gfs_subset(params: dict[str, str]) -> bytes:
    return _download_gfs_subset_cached(tuple(sorted(params.items())))


@lru_cache(maxsize=256)
def _download_gfs_subset_cached(params_key: tuple[tuple[str, str], ...]) -> bytes:
    params = dict(params_key)
    last_error: Exception | None = None

    for attempt in range(1, NETWORK_RETRIES + 1):
        try:
            response = requests.get(NOMADS_GFS_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()

            content = response.content
            if not content:
                raise WeatherDataUnavailable("NOAA returned an empty response.")
            if not content.startswith(b"GRIB"):
                preview = response.text[:120].strip().replace("\n", " ")
                raise WeatherDataUnavailable(f"NOAA returned a non-GRIB payload: {preview}")

            return content
        except (requests.RequestException, WeatherDataUnavailable) as exc:
            last_error = exc
            if attempt < NETWORK_RETRIES:
                time.sleep(0.5 * attempt)

    raise WeatherDataUnavailable(str(last_error) if last_error else "NOAA download failed.")


def _convert_grib_to_records(
    content: bytes,
    request_info: GfsRequest,
    lat: float,
    lon: float,
    keep_downloaded_files: bool = False,
    download_dir: Path | None = None,
) -> list[GribRecord]:
    wgrib2_path = _resolve_wgrib2()

    with tempfile.TemporaryDirectory() as temp_dir:
        grib_path = Path(temp_dir) / "subset.grib2"
        csv_path = Path(temp_dir) / "subset.csv"
        grib_path.write_bytes(content)

        completed = subprocess.run(
            [
                wgrib2_path, str(grib_path),
                "-not", r":(PRATE|CRAIN):surface:[^:]* (ave|acc)( [^:]*)?:",
                "-csv", str(csv_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise WeatherDataUnavailable(
                completed.stderr.strip() or "wgrib2 failed to parse the GRIB file."
            )

        if keep_downloaded_files and download_dir is not None:
            _persist_downloaded_files(
                grib_path,
                csv_path,
                request_info,
                lat,
                lon,
                download_dir,
            )

        return _read_csv_records(csv_path)


def _resolve_wgrib2() -> str:
    candidates = (
        os.getenv("WGRIB2_BIN"),
        shutil.which("wgrib2"),
        *WGRIB2_FALLBACKS,
    )
    for candidate in candidates:
        if not candidate:
            continue

        path = Path(candidate)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)

    raise WeatherDataUnavailable(
        "Forecast mode requires wgrib2. Install it on PATH or set WGRIB2_BIN to the executable."
    )


def _read_csv_records(csv_path: Path) -> list[GribRecord]:
    records: list[GribRecord] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) == 7:
                init_time, valid_time, variable, level, longitude, latitude, value = row
            elif len(row) == 6:
                init_time = ""
                valid_time, variable, level, longitude, latitude, value = row
            else:
                continue

            records.append(
                GribRecord(
                    init_time=init_time,
                    valid_time=valid_time,
                    variable=variable,
                    level=level,
                    longitude=float(longitude),
                    latitude=float(latitude),
                    value=float(value),
                )
            )

    if not records:
        raise WeatherDataUnavailable("wgrib2 did not emit any rows for the requested subset.")

    return records


def _resolve_download_dir(
    keep_downloaded_files: bool,
    download_dir: str | Path | None,
    default_dir: Path,
) -> Path | None:
    if download_dir is not None:
        return Path(download_dir)
    if keep_downloaded_files:
        return default_dir
    return None


def _persist_downloaded_files(
    grib_path: Path,
    csv_path: Path,
    request_info: GfsRequest,
    lat: float,
    lon: float,
    download_dir: Path,
) -> tuple[Path, Path]:
    download_dir.mkdir(parents=True, exist_ok=True)
    artifact_stem = _artifact_stem(request_info, lat, lon)

    persisted_grib_path = download_dir / f"{artifact_stem}.grib2"
    persisted_csv_path = download_dir / f"{artifact_stem}.csv"

    shutil.copy2(grib_path, persisted_grib_path)
    shutil.copy2(csv_path, persisted_csv_path)

    LOGGER.info(
        "Saved NOAA GFS artifacts to %s and %s",
        persisted_grib_path,
        persisted_csv_path,
    )

    return persisted_grib_path, persisted_csv_path


def _artifact_stem(request_info: GfsRequest, lat: float, lon: float) -> str:
    return (
        f"gfs_{request_info.cycle_date}_t{request_info.cycle_hour:02d}z"
        f"_f{request_info.forecast_hour:03d}_lat{_coord_token(lat)}_lon{_coord_token(lon)}"
    )


def _coord_token(value: float) -> str:
    return f"{value:+0.4f}".replace("+", "p").replace("-", "m").replace(".", "p")


def cleanup_cached_artifacts(
    *,
    lat: float,
    lon: float,
    mode: str,
    keep_downloaded_files: bool,
    download_dir: str | Path | None,
    prediction_time: datetime,
    time_window_hours: Iterable[int | float] | None,
) -> None:
    """Remove cached artifacts that fall outside the active forecast or observed window."""

    try:
        normalized_mode = _normalize_mode(mode)
    except ValueError:
        return

    default_dir = DEFAULT_DOWNLOAD_DIR if normalized_mode == "forecast" else DEFAULT_OBS_DOWNLOAD_DIR
    resolved_download_dir = _resolve_download_dir(
        keep_downloaded_files=keep_downloaded_files,
        download_dir=download_dir,
        default_dir=default_dir,
    )
    if resolved_download_dir is None or not resolved_download_dir.exists():
        return

    try:
        if normalized_mode == "forecast":
            _cleanup_forecast_cache(
                resolved_download_dir,
                lat=lat,
                lon=lon,
                prediction_time=prediction_time,
                time_window_hours=time_window_hours,
            )
        else:
            _cleanup_observed_cache(
                resolved_download_dir,
                lat=lat,
                lon=lon,
                reference_time=min(datetime.now(timezone.utc), prediction_time),
                time_window_hours=time_window_hours,
            )
    except OSError as exc:
        LOGGER.debug(
            "Unable to prune cached %s artifacts in %s: %s",
            normalized_mode,
            resolved_download_dir,
            exc,
        )


def _cleanup_forecast_cache(
    download_dir: Path,
    *,
    lat: float,
    lon: float,
    prediction_time: datetime,
    time_window_hours: Iterable[int | float] | None,
) -> None:
    coord_fragment = f"lat{_coord_token(lat)}_lon{_coord_token(lon)}"
    keep_times = {
        _truncate_to_hour(prediction_time + timedelta(hours=hour_offset))
        for hour_offset in _normalize_cache_hours(
            time_window_hours,
            default_hours=(0,),
            max_hours=FORECAST_CACHE_RETENTION_HOURS,
        )
    }

    for path in download_dir.iterdir():
        if not path.is_file() or coord_fragment not in path.name:
            continue
        valid_time = _forecast_cache_valid_time(path.name)
        if valid_time is None or valid_time in keep_times:
            continue
        _unlink_path(path)


def _cleanup_observed_cache(
    download_dir: Path,
    *,
    lat: float,
    lon: float,
    reference_time: datetime,
    time_window_hours: Iterable[int | float] | None,
) -> None:
    coord_fragment = f"lat{_coord_token(lat)}_lon{_coord_token(lon)}"
    retention_hours = max(
        _normalize_cache_hours(
            time_window_hours,
            default_hours=(0,),
            max_hours=OBSERVED_CACHE_RETENTION_HOURS,
        )
    )
    retention = max(timedelta(hours=retention_hours), GOES_MAX_SCAN_AGE)
    stale_before = reference_time.astimezone(timezone.utc) - retention

    for path in download_dir.iterdir():
        if not path.is_file():
            continue

        if path.name.startswith("observed_") and coord_fragment in path.name:
            if _path_mtime(path) < stale_before:
                _unlink_path(path)
            continue

        goes_time = _goes_cache_time(path.name)
        if goes_time is None:
            continue
        if goes_time < stale_before:
            _unlink_path(path)


def _normalize_cache_hours(
    hours: Iterable[int | float] | None,
    *,
    default_hours: tuple[int, ...],
    max_hours: int,
) -> tuple[int | float, ...]:
    return normalize_time_offsets(hours, default_hours, max_hours)


def _forecast_cache_valid_time(filename: str) -> datetime | None:
    match = FORECAST_CACHE_ARTIFACT_PATTERN.match(filename)
    if match is None:
        return None

    cycle_date, cycle_hour, forecast_hour = match.groups()
    cycle_time = datetime.strptime(f"{cycle_date}{cycle_hour}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
    return cycle_time + timedelta(hours=int(forecast_hour))


def _goes_cache_time(filename: str) -> datetime | None:
    timestamp = _extract_goes_timestamp(filename)
    if not timestamp:
        return None
    return datetime.strptime(timestamp, "%Y%m%d %H%M%Sz").replace(tzinfo=timezone.utc)


def _path_mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _truncate_to_hour(moment: datetime) -> datetime:
    normalized_moment = moment.astimezone(timezone.utc)
    return normalized_moment.replace(minute=0, second=0, microsecond=0)


def _unlink_path(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return


def _request_nws_json(url: str) -> dict[str, object]:
    headers = {
        "Accept": "application/geo+json",
        "User-Agent": NWS_USER_AGENT,
    }
    last_error: Exception | None = None

    for attempt in range(1, NETWORK_RETRIES + 1):
        try:
            response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < NETWORK_RETRIES:
                time.sleep(0.5 * attempt)

    raise WeatherDataUnavailable(str(last_error) if last_error else "NWS observation request failed.")


def _select_best_metar_station(
    stations_data: dict[str, object],
    *,
    at_time: datetime | None = None,
) -> tuple[dict[str, object], MetarObservation]:
    features = stations_data.get("features")
    if not isinstance(features, list) or not features:
        raise WeatherDataUnavailable("NWS did not return any observation stations.")

    best_choice: tuple[int, dict[str, object], MetarObservation] | None = None

    for feature in features[:MAX_OBS_STATIONS]:
        if not isinstance(feature, dict):
            continue

        properties = feature.get("properties")
        if not isinstance(properties, dict):
            continue

        station_identifier = str(properties.get("stationIdentifier", "")).strip().upper()
        if not station_identifier:
            continue

        if at_time is None:
            metar_records = _request_awc_metar_records(station_identifier)
        else:
            metar_records = _request_awc_metar_records(station_identifier, at_time.replace(microsecond=0))
        candidates = [_build_metar_observation(station_identifier, record) for record in metar_records]
        if at_time is not None:
            earliest = _format_compact_utc_timestamp(at_time - METAR_MAX_AGE, include_seconds=False)
            latest = _format_compact_utc_timestamp(at_time, include_seconds=False)
            candidates = [candidate for candidate in candidates if earliest <= candidate.timestamp <= latest]
        if not candidates:
            continue

        metar_observation = max(candidates, key=lambda candidate: candidate.timestamp)
        score = _score_metar_record(metar_observation.raw_record)
        if best_choice is None or score > best_choice[0]:
            best_choice = (score, feature, metar_observation)
        if score >= 3:
            break

    if best_choice is None:
        raise WeatherDataUnavailable("Unable to retrieve any nearby METAR observations.")

    return best_choice[1], best_choice[2]


def _request_awc_metar_records(station_identifier: str, at_time: datetime | None = None) -> list[dict[str, object]]:
    return _request_awc_records_cached(station_identifier, at_time or datetime.now(timezone.utc).replace(microsecond=0))


@lru_cache(maxsize=256)
def _request_awc_records_cached(station_identifier: str, at_time: datetime) -> list[dict[str, object]]:
    headers = {
        "Accept": "application/json",
        "User-Agent": NWS_USER_AGENT,
    }
    params = {
        "ids": station_identifier,
        "format": "json",
        "date": at_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hours": "2",
    }
    last_error: Exception | None = None

    for attempt in range(1, NETWORK_RETRIES + 1):
        try:
            response = requests.get(
                AWC_METAR_URL,
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, list):
                raise WeatherDataUnavailable("Aviation Weather Center returned a non-list METAR payload.")
            return [record for record in data if isinstance(record, dict)]
        except (requests.RequestException, ValueError, WeatherDataUnavailable) as exc:
            last_error = exc
            if attempt < NETWORK_RETRIES:
                time.sleep(0.5 * attempt)

    raise WeatherDataUnavailable(str(last_error) if last_error else "METAR request failed.")


def _score_metar_record(record: dict[str, object]) -> int:
    if not isinstance(record, dict):
        return 0

    score = 0
    if math.isfinite(_float_or_nan(record.get("temp"))):
        score += 1
    if record.get("rawOb"):
        score += 1
    if isinstance(record.get("clouds"), list):
        score += 1
    if _extract_metar_precipitation(record) > 0.0:
        score += 1

    return score


def _build_metar_observation(
    station_identifier: str,
    record: dict[str, object],
) -> MetarObservation:
    return MetarObservation(
        station_identifier=station_identifier,
        raw_record=record,
        precipitation=_extract_metar_precipitation(record),
        high_cloud_cover=_extract_metar_high_cloud_cover(record),
        timestamp=_extract_metar_timestamp(record),
        surface_visibility=_extract_metar_surface_visibility(record),
        fog_presence=_extract_metar_fog_presence(record),
    )


def _extract_metar_high_cloud_cover(record: dict[str, object]) -> float:
    clouds = record.get("clouds")
    if not isinstance(clouds, list):
        return MISSING_VALUE

    high_cloud_fractions: list[float] = []
    for layer in clouds:
        if not isinstance(layer, dict):
            continue
        base_feet = _float_or_nan(layer.get("base"))
        cover = str(layer.get("cover", "")).upper()
        if math.isfinite(base_feet) and base_feet >= METAR_HIGH_CLOUD_BASE_FEET:
            fraction = _cloud_amount_fraction(cover)
            if math.isfinite(fraction):
                high_cloud_fractions.append(fraction)

    if high_cloud_fractions:
        return max(high_cloud_fractions)
    if clouds:
        return 0.0
    return MISSING_VALUE


def _extract_metar_precipitation(record: dict[str, object]) -> float:
    if not record.get("rawOb") and not record.get("wxString"):
        return MISSING_VALUE
    # Rain-equivalent intensity proxy (mm/h), not a measured rate. Exclude remarks.
    text = (str(record.get("rawOb") or "").split(" RMK", 1)[0] + " " + str(record.get("wxString") or "")).upper()
    values = []
    for token in text.split():
        if token == "VCSH":
            values.append(0.5)  # vicinity, direction unknown
        elif re.fullmatch(r"[+-]?(?:VC|SH|TS|FZ)?(?:RA|DZ)(?:RA|DZ|SN|PL|GR|GS)*", token):
            values.append((0.2 if "DZ" in token and "RA" not in token else 1.0) * (0.3 if token.startswith("-") else 3.0 if token.startswith("+") else 1.0))
    return max(values, default=0.0)


def _metar_layer_cover(record: dict[str, object], minimum: float, maximum: float) -> float:
    values = [
        COVERAGE_FRACTION_BY_NAME[layer.coverage]
        for layer in parse_metar(record).layers
        if layer.base_m is not None and minimum * FEET_TO_METERS <= layer.base_m < maximum * FEET_TO_METERS
    ]
    if values:
        return max(values)
    return 0.0 if _extract_metar_total_cloud_cover(record) == 0.0 else MISSING_VALUE


def _extract_metar_total_cloud_cover(record: dict[str, object]) -> float:
    layers = parse_metar(record).layers
    if layers:
        return max(COVERAGE_FRACTION_BY_NAME[layer.coverage] for layer in layers)
    body = str(record.get("rawOb", "")).split(" RMK", 1)[0].split()
    if any(token in {"CLR", "SKC", "NSC", "NCD", "CAVOK"} for token in body) or record.get("clouds") == []:
        return 0.0
    return MISSING_VALUE


def _extract_metar_surface_visibility(record: dict[str, object]) -> float:
    direct_value = _parse_metar_visibility(record.get("visib"))
    if math.isfinite(direct_value):
        return direct_value

    raw_ob = str(record.get("rawOb", "")).upper()
    if not raw_ob:
        return MISSING_VALUE

    tokens = raw_ob.split()
    for index, token in enumerate(tokens):
        if not token.endswith("SM"):
            continue
        previous_token = tokens[index - 1] if index > 0 else None
        parsed_value = _parse_metar_visibility(token, previous_token=previous_token)
        if math.isfinite(parsed_value):
            return parsed_value

    return MISSING_VALUE


def _parse_metar_visibility(value: object, previous_token: str | None = None) -> float:
    if value is None:
        return MISSING_VALUE

    if isinstance(value, (int, float)):
        return max(0.0, float(value))

    raw_value = str(value).strip().upper()
    if not raw_value:
        return MISSING_VALUE

    if raw_value.endswith("SM"):
        raw_value = raw_value[:-2]

    prefix = ""
    if raw_value.startswith(("M", "P")):
        prefix = raw_value[0]
        raw_value = raw_value[1:]

    whole_number = 0.0
    if previous_token is not None and raw_value.count("/") == 1 and previous_token.isdigit():
        whole_number = float(previous_token)

    try:
        if "/" in raw_value:
            numerator_text, denominator_text = raw_value.split("/", maxsplit=1)
            fraction = float(numerator_text) / float(denominator_text)
            parsed_value = whole_number + fraction
        else:
            parsed_value = float(raw_value)
    except ValueError:
        return MISSING_VALUE

    if prefix == "M":
        return max(0.0, parsed_value)
    return max(0.0, parsed_value)


def _extract_metar_fog_presence(record: dict[str, object]) -> float:
    if not record.get("rawOb") and not record.get("wxString"):
        return MISSING_VALUE
    codes = parse_metar(record).weather_codes
    if "FG" in codes:
        return 1.0
    if "BR" in codes:
        return 0.7
    return 0.0


def _extract_metar_ice_crystals(record: dict[str, object]) -> float:
    if not record.get("rawOb") and not record.get("wxString"):
        return MISSING_VALUE
    return float("IC" in parse_metar(record).weather_codes)


def _extract_metar_patchy_fog(record: dict[str, object]) -> float:
    if not record.get("rawOb") and not record.get("wxString"):
        return MISSING_VALUE
    report = str(record.get("rawOb") or "").upper().split(" RMK", 1)[0]
    weather = str(record.get("wxString") or "").upper()
    return float(bool({"BCFG", "PRFG", "MIFG", "VCFG"} & set((report + " " + weather).split())))


def _get_goes_observation(
    lat: float,
    lon: float,
    download_dir: Path | None = None,
    *,
    at_time: datetime | None = None,
) -> GoesObservation:
    reference = datetime.now(timezone.utc)
    now = min(reference, _resolve_snapshot_time(at_time, default=reference))
    temporary_download_dir: tempfile.TemporaryDirectory[str] | None = None
    effective_download_dir = download_dir
    if effective_download_dir is None:
        temporary_download_dir = tempfile.TemporaryDirectory(prefix="goes-ccl-")
        effective_download_dir = Path(temporary_download_dir.name)

    try:
        bucket, key = _find_latest_goes_object(now, lon)
        downloaded_path = _download_goes_object(bucket, key, effective_download_dir)
        covers = _extract_goes_cloud_layers(downloaded_path, lat, lon)
        product_fields: dict[str, float] = {}
        raw_cod = MISSING_VALUE
        product_specs = {
            GOES_CLOUD_DEPTH_PRODUCT_PREFIX: (GOES_CLOUD_DEPTH_VARIABLE, "cloud_optical_depth", 0, 160, 4),
            **GOES_PRODUCT_FIELDS,
        }
        for prefix, (variable, field_name, minimum, maximum, bad_bits) in product_specs.items():
            try:
                product_key = _matching_goes_product(bucket, key, prefix, now)
                if product_key is None:
                    continue
                path = _download_goes_object(bucket, product_key, effective_download_dir)
                values = _extract_goes_product_grid(path, lat, lon, variable, minimum, maximum, bad_bits)
                if not values:
                    continue
                if prefix == GOES_CLOUD_DEPTH_PRODUCT_PREFIX:
                    raw_cod = median(values)
                elif variable == "Phase":
                    # An integer phase code is categorical. Ties mean phase is ambiguous.
                    modes = multimode(values)
                    if len(modes) == 1:
                        product_fields[field_name] = modes[0]
                else:
                    product_fields[field_name] = median(values)
                    if variable == "CPS" and len(values) > 1 and product_fields[field_name] > 0:
                        product_fields["cloud_particle_size_cv"] = pstdev(values) / product_fields[field_name]
            except GOES_OBSERVATION_ERRORS as exc:
                LOGGER.debug("Unable to load %s for lat=%s lon=%s: %s", prefix, lat, lon, exc)

        return GoesObservation(
            bucket=bucket,
            key=key,
            high_cloud_cover=max(covers["high"], default=MISSING_VALUE),
            cloud_cover_grid=covers["high"],
            cloud_optical_thickness=_normalize_cloud_optical_depth(raw_cod),
            downloaded_path=downloaded_path if download_dir is not None else None,
            timestamp=_extract_goes_timestamp(key),
            total_cloud_cover=mean(covers["total"]) if covers["total"] else MISSING_VALUE,
            total_cloud_cover_grid=covers["total"],
            cloud_optical_depth=raw_cod,
            cloud_cover_low=mean(covers["low"]) if covers["low"] else MISSING_VALUE,
            cloud_cover_mid=mean(covers["mid"]) if covers["mid"] else MISSING_VALUE,
            product_fields=product_fields,
        )
    finally:
        if temporary_download_dir is not None:
            temporary_download_dir.cleanup()


def _find_latest_goes_object(
    now: datetime,
    lon: float,
    product_prefix: str = GOES_PRODUCT_PREFIX,
) -> tuple[str, str]:
    for bucket in _preferred_goes_buckets(lon):
        for target_time in (now, now - timedelta(hours=1)):
            prefix = f"{product_prefix}/{target_time:%Y/%j/%H}/"
            try:
                keys = _list_s3_keys(bucket, prefix)
            except (requests.RequestException, WeatherDataUnavailable) as exc:
                LOGGER.debug("GOES listings unavailable for %s: %s", bucket, exc)
                break
            for key in reversed(keys):
                scan = _goes_key_datetime(key, GOES_START_TIME_PATTERN)
                created = _goes_key_datetime(key, GOES_CREATED_TIME_PATTERN)
                if scan is not None and now - GOES_MAX_SCAN_AGE <= scan <= now and (created is None or created <= now):
                    return bucket, key

    raise WeatherDataUnavailable("Unable to find a recent GOES cloud-layer product.")


def _preferred_goes_buckets(lon: float) -> tuple[str, ...]:
    if lon >= -105.0:
        return GOES_EAST_BUCKETS + GOES_WEST_BUCKETS
    return GOES_WEST_BUCKETS + GOES_EAST_BUCKETS


def _list_s3_keys(bucket: str, prefix: str) -> tuple[str, ...]:
    return _list_s3_keys_cached(bucket, prefix, int(time.time()) // 120)


@lru_cache(maxsize=512)
def _list_s3_keys_cached(bucket: str, prefix: str, refresh_interval: int) -> tuple[str, ...]:
    url = f"https://{bucket}.s3.amazonaws.com/"
    params = {
        "list-type": "2",
        "prefix": prefix,
        "max-keys": "1000",
    }
    response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()

    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    try:
        root = ET.fromstring(response.text)
    except ET.ParseError as exc:
        raise WeatherDataUnavailable("Unable to parse the public weather archive listing.") from exc
    keys = tuple(
        element.text
        for element in root.findall("s3:Contents/s3:Key", namespace)
        if element.text
    )
    return keys


def _matching_goes_product(bucket: str, cloud_layer_key: str, product: str, at_time: datetime) -> str | None:
    parts = cloud_layer_key.split("/")
    scan = GOES_START_TIME_PATTERN.search(cloud_layer_key)
    if len(parts) != 5 or scan is None:
        return None
    prefix = "/".join((product, *parts[1:-1])) + "/"
    for key in reversed(_list_s3_keys(bucket, prefix)):
        if scan.group(0) in key:
            created = _goes_key_datetime(key, GOES_CREATED_TIME_PATTERN)
            if created is None or created <= at_time:
                return key
    return None


@lru_cache(maxsize=12)
def _download_goes_bytes(bucket: str, key: str) -> bytes:
    url = f"https://{bucket}.s3.amazonaws.com/{key}"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.content


def _download_goes_object(bucket: str, key: str, download_dir: Path | None) -> Path:
    target_dir = download_dir or Path(tempfile.mkdtemp(prefix="goes-ccl-"))
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / Path(key).name
    if not target_path.exists():
        with GOES_DOWNLOAD_LOCK:
            if not target_path.exists():
                with tempfile.NamedTemporaryFile(dir=target_dir) as temporary:
                    temporary.write(_download_goes_bytes(bucket, key))
                    temporary.flush()
                    try:
                        os.link(temporary.name, target_path)
                    except FileExistsError:
                        pass
    return target_path


def _goes_dependencies():
    try:
        import numpy as np
        from netCDF4 import Dataset
        from pyproj import Proj
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise WeatherDataUnavailable("GOES dependencies are not installed.") from exc
    return np, Dataset, Proj


def _goes_grid(dataset, variable_name, window, np, *, bad_bits=None):
    variable = dataset.variables.get(variable_name)
    if variable is None:
        return None
    values = np.ma.asarray(variable[window], dtype=float).filled(np.nan)
    quality = dataset.variables.get("DQF")
    if quality is not None:
        flags = np.ma.asarray(quality[window], dtype=np.int64).filled(-1)
        good = flags == 0 if bad_bits is None else (flags >= 0) & ((flags & bad_bits) == 0)
        values = np.where(good, values, np.nan)
    return values


def _extract_goes_cloud_layers(goes_path: Path, lat: float, lon: float) -> dict[str, tuple[float, ...]]:
    np, Dataset, Proj = _goes_dependencies()
    with GOES_READ_LOCK, Dataset(goes_path) as dataset:
        window = _resolve_goes_window(dataset, lat, lon, np=np, Proj=Proj)
        covers = {}
        for layer, variables in (
            ("low", GOES_LOW_CLOUD_VARIABLES),
            ("mid", GOES_MID_CLOUD_VARIABLES),
            ("high", GOES_HIGH_CLOUD_VARIABLES),
            ("total", ("TCF",)),
        ):
            grids = []
            for name in variables:
                grid = _goes_grid(dataset, name, window, np)
                if grid is not None:
                    if layer != "total":
                        grid = grid / 100.0
                    grids.append(np.where((0 <= grid) & (grid <= 1), grid, np.nan))
            # Layer overlap is unavailable. The larger fraction is a lower bound
            # on the combined cover of the layers in the band.
            combined = np.fmax.reduce(grids) if grids else np.array([])
            covers[layer] = tuple(float(value) for value in combined[np.isfinite(combined)])
    return covers


def _extract_goes_high_cloud_cover(goes_path: Path, lat: float, lon: float) -> float:
    return _extract_goes_cloud_cover_sample(goes_path, lat, lon)[0]


def _extract_goes_cloud_cover_sample(goes_path: Path, lat: float, lon: float) -> tuple[float, tuple[float, ...]]:
    values = _extract_goes_cloud_layers(goes_path, lat, lon)["high"]
    return max(values, default=MISSING_VALUE), values


def _extract_goes_total_cloud_cover_sample(goes_path: Path, lat: float, lon: float) -> tuple[float, tuple[float, ...]]:
    values = _extract_goes_cloud_layers(goes_path, lat, lon)["total"]
    return (mean(values) if values else MISSING_VALUE), values


def _extract_goes_product_grid(goes_path, lat, lon, variable_name, minimum, maximum, bad_bits):
    np, Dataset, Proj = _goes_dependencies()
    with GOES_READ_LOCK, Dataset(goes_path) as dataset:
        window = _resolve_goes_window(dataset, lat, lon, np=np, Proj=Proj)
        grid = _goes_grid(dataset, variable_name, window, np, bad_bits=bad_bits)
        if grid is None:
            return ()
        return tuple(float(value) for value in grid[np.isfinite(grid) & (grid >= minimum) & (grid <= maximum)])


def _extract_goes_cloud_optical_thickness(goes_path: Path, lat: float, lon: float, *, raw: bool = False) -> float:
    values = _extract_goes_product_grid(goes_path, lat, lon, GOES_CLOUD_DEPTH_VARIABLE, 0, 160, 4)
    optical_depth = median(values) if values else MISSING_VALUE
    return optical_depth if raw else _normalize_cloud_optical_depth(optical_depth)


def _resolve_goes_window(dataset, lat: float, lon: float, *, np, Proj):
    projection = dataset.variables["goes_imager_projection"]
    perspective_height = float(projection.perspective_point_height)
    projector = Proj(
        proj="geos",
        h=perspective_height,
        lon_0=float(projection.longitude_of_projection_origin),
        sweep=projection.sweep_angle_axis,
        a=float(projection.semi_major_axis),
        b=float(projection.semi_minor_axis),
    )

    projected_x, projected_y = projector(lon, lat)
    scan_x = projected_x / perspective_height
    scan_y = projected_y / perspective_height

    x_values = dataset.variables["x"][:]
    y_values = dataset.variables["y"][:]
    if not (float(x_values.min()) <= scan_x <= float(x_values.max())):
        raise WeatherDataUnavailable("Location is outside the available GOES scan for the selected file.")
    if not (float(y_values.min()) <= scan_y <= float(y_values.max())):
        raise WeatherDataUnavailable("Location is outside the available GOES scan for the selected file.")

    x_index = int(np.argmin(np.abs(x_values - scan_x)))
    y_index = int(np.argmin(np.abs(y_values - scan_y)))
    return (
        slice(max(0, y_index - 1), y_index + 2),
        slice(max(0, x_index - 1), x_index + 2),
    )


def _float_or_nan(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return MISSING_VALUE


def _cloud_amount_fraction(amount: str) -> float:
    return {
        "CLR": 0.0,
        "SKC": 0.0,
        "NCD": 0.0,
        "NSC": 0.0,
        "FEW": 0.125,
        "SCT": 0.375,
        "BKN": 0.75,
        "OVC": 1.0,
        "VV": 1.0,
    }.get(amount, MISSING_VALUE)


def _persist_observed_files(
    points_data: dict[str, object],
    stations_data: dict[str, object],
    station_feature: dict[str, object],
    metar_observation: MetarObservation,
    goes_observation: GoesObservation,
    lat: float,
    lon: float,
    download_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    download_dir.mkdir(parents=True, exist_ok=True)
    station_identifier = str(
        station_feature.get("properties", {}).get("stationIdentifier", "unknown")
    ).lower()
    artifact_stem = f"observed_{station_identifier}_lat{_coord_token(lat)}_lon{_coord_token(lon)}"

    points_path = download_dir / f"{artifact_stem}.points.json"
    stations_path = download_dir / f"{artifact_stem}.stations.json"
    metar_path = download_dir / f"{artifact_stem}.metar.json"
    goes_path = download_dir / f"{artifact_stem}.goes.nc"

    points_path.write_text(json.dumps(points_data, indent=2, sort_keys=True), encoding="utf-8")
    stations_path.write_text(json.dumps(stations_data, indent=2, sort_keys=True), encoding="utf-8")
    metar_path.write_text(
        json.dumps(metar_observation.raw_record, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if goes_observation.downloaded_path is not None and goes_observation.downloaded_path.exists():
        shutil.copy2(goes_observation.downloaded_path, goes_path)

    LOGGER.info(
        "Saved observed weather artifacts to %s, %s, %s, and %s",
        points_path,
        stations_path,
        metar_path,
        goes_path,
    )

    return points_path, stations_path, metar_path, goes_path


def _extract_weather_payload(records: Iterable[GribRecord], lat: float, lon: float) -> dict[str, object]:
    records = list(records)
    selectors = {
        "temp_250": ("TMP", {"250 mb"}, _kelvin_to_celsius),
        "surface_height_m": ("HGT", {"surface"}, float),
        "humidity_250": ("RH", {"250 mb"}, float),
        "cloud_cover_high": ("HCDC", {"high cloud layer"}, _percent_to_fraction),
        "cloud_cover_total": ("TCDC", {"entire atmosphere", "entire atmosphere (considered as a single layer)"}, _percent_to_fraction),
        "cloud_cover_low": ("LCDC", {"low cloud layer"}, _percent_to_fraction),
        "cloud_cover_mid": ("MCDC", {"middle cloud layer"}, _percent_to_fraction),
        "precipitation": ("PRATE", {"surface"}, lambda value: max(0.0, value) * 3600.0),
    }

    weather: dict[str, object] = {}
    for key, (variable, levels, converter) in selectors.items():
        record = _find_nearest_record(records, lat, lon, variable, levels)
        weather[key] = converter(record.value) if record else MISSING_VALUE

    for layer, pressure in (("low", 850), ("mid", 600), ("high", 250)):
        level = {f"{pressure} mb"}
        weather[f"wind_u_{layer}"] = _extract_nearest_value(records, lat, lon, "UGRD", level)
        weather[f"wind_v_{layer}"] = _extract_nearest_value(records, lat, lon, "VGRD", level)

    rain_flag = _extract_nearest_value(records, lat, lon, "CRAIN", {"surface"})
    weather["rain_phase_confirmed"] = rain_flag
    if math.isfinite(rain_flag) and rain_flag <= 0 and math.isfinite(weather["precipitation"]):
        weather["precipitation"] = 0.0

    cloud_cover_grid = _extract_neighborhood_values(
        records,
        lat,
        lon,
        "HCDC",
        {"high cloud layer"},
        converter=_percent_to_fraction,
    )
    cloud_water_mixing_ratio = _extract_nearest_value(records, lat, lon, "CLWMR", {"250 mb"})
    ice_mixing_ratio_300 = _extract_nearest_value(records, lat, lon, "ICMR", {"300 mb"})
    ice_mixing_ratio_250 = _extract_nearest_value(records, lat, lon, "ICMR", {"250 mb"})
    ice_mixing_ratio_200 = _extract_nearest_value(records, lat, lon, "ICMR", {"200 mb"})
    weather["cloud_cover_grid"] = cloud_cover_grid
    weather["total_cloud_cover_grid"] = _extract_neighborhood_values(
        records, lat, lon, "TCDC", {"entire atmosphere", "entire atmosphere (considered as a single layer)"},
        converter=_percent_to_fraction,
    )
    weather["condensate_proxy"] = _estimate_gfs_cloud_optical_thickness(
        ice_mixing_ratio=ice_mixing_ratio_250,
        cloud_water_mixing_ratio=cloud_water_mixing_ratio,
    )
    weather["cloud_optical_thickness"] = weather["condensate_proxy"]
    weather["ice_cloud_fraction"] = _estimate_ice_cloud_fraction(
        ice_mixing_ratio=ice_mixing_ratio_250,
        cloud_water_mixing_ratio=cloud_water_mixing_ratio,
    )
    weather["ice_300mb"] = estimate_ice_presence_signal(ice_mixing_ratio_300)
    weather["ice_250mb"] = estimate_ice_presence_signal(ice_mixing_ratio_250)
    weather["ice_200mb"] = estimate_ice_presence_signal(ice_mixing_ratio_200)
    weather["wind_shear_250"] = _estimate_wind_shear_proxy(
        _extract_neighborhood_values(records, lat, lon, "UGRD", {"250 mb"}),
        _extract_neighborhood_values(records, lat, lon, "VGRD", {"250 mb"}),
    )
    weather["wind_spread_250"] = weather["wind_shear_250"]
    weather["richardson_number"] = _bulk_richardson(records, lat, lon)
    weather["vertical_velocity_variance"] = _estimate_vertical_velocity_variance(
        _extract_neighborhood_values(records, lat, lon, "VVEL", {"250 mb"}),
    )

    return weather


def _extract_nearest_value(
    records: Iterable[GribRecord],
    lat: float,
    lon: float,
    variable: str,
    levels: set[str],
) -> float:
    record = _find_nearest_record(records, lat, lon, variable, levels)
    return record.value if record is not None else MISSING_VALUE


def _extract_neighborhood_values(
    records: Iterable[GribRecord],
    lat: float,
    lon: float,
    variable: str,
    levels: set[str],
    *,
    converter=float,
    limit: int = FORECAST_NEIGHBORHOOD_LIMIT,
) -> list[float]:
    values: list[float] = []
    for record in _find_nearest_records(records, lat, lon, variable, levels, limit=limit):
        converted_value = converter(record.value)
        if math.isfinite(converted_value):
            values.append(float(converted_value))
    return values


def _find_nearest_record(
    records: Iterable[GribRecord],
    lat: float,
    lon: float,
    variable: str,
    levels: set[str],
) -> GribRecord | None:
    candidates = _find_nearest_records(records, lat, lon, variable, levels, limit=1)
    if not candidates:
        return None

    return candidates[0]


def _find_nearest_records(
    records: Iterable[GribRecord],
    lat: float,
    lon: float,
    variable: str,
    levels: set[str],
    *,
    limit: int,
) -> list[GribRecord]:
    normalized_levels = {level.casefold() for level in levels}
    candidates = [
        record
        for record in records
        if record.variable == variable and record.level.casefold() in normalized_levels
    ]
    if not candidates:
        return []

    return sorted(
        candidates,
        key=lambda record: _distance(
            record.latitude,
            _normalize_longitude(record.longitude),
            lat,
            lon,
        ),
    )[:limit]


def _distance(record_lat: float, record_lon: float, target_lat: float, target_lon: float) -> float:
    lon_delta = abs(record_lon - target_lon)
    lon_delta = min(lon_delta, 360.0 - lon_delta)
    lat_delta = record_lat - target_lat
    return (lat_delta * lat_delta) + (lon_delta * lon_delta)


def _normalize_longitude(longitude: float) -> float:
    return ((longitude + 180.0) % 360.0) - 180.0


def _kelvin_to_celsius(value: float) -> float:
    return value - 273.15


def _percent_to_fraction(value: float) -> float:
    return value / 100.0


def _estimate_gfs_cloud_optical_thickness(
    *,
    ice_mixing_ratio: float,
    cloud_water_mixing_ratio: float,
) -> float:
    condensate = 0.0
    if math.isfinite(ice_mixing_ratio):
        condensate += max(0.0, ice_mixing_ratio)
    if math.isfinite(cloud_water_mixing_ratio):
        condensate += max(0.0, cloud_water_mixing_ratio)
    if not math.isfinite(ice_mixing_ratio) and not math.isfinite(cloud_water_mixing_ratio):
        return MISSING_VALUE
    return _clamp_unit_interval(1.0 - math.exp(-(condensate / GFS_CLOUD_CONDENSATE_SCALE)))


def _estimate_ice_cloud_fraction(
    *,
    ice_mixing_ratio: float,
    cloud_water_mixing_ratio: float,
) -> float:
    ice_component = max(0.0, ice_mixing_ratio) if math.isfinite(ice_mixing_ratio) else 0.0
    liquid_component = (
        max(0.0, cloud_water_mixing_ratio)
        if math.isfinite(cloud_water_mixing_ratio)
        else 0.0
    )
    total = ice_component + liquid_component
    if total <= 0.0:
        return MISSING_VALUE
    return _clamp_unit_interval(ice_component / total)


def estimate_ice_presence_signal(ice_mixing_ratio: float) -> float:
    """Normalize the ice mixing ratio to the model’s ice-presence scale."""
    if not math.isfinite(ice_mixing_ratio) or ice_mixing_ratio < 0.0:
        return MISSING_VALUE
    return _clamp_unit_interval(1.0 - math.exp(-(ice_mixing_ratio / GFS_ICE_MIXING_RATIO_SCALE)))


_estimate_ice_presence_signal = estimate_ice_presence_signal


def _estimate_wind_shear_proxy(u_values: list[float], v_values: list[float]) -> float:
    if len(u_values) < 2 or len(v_values) < 2:
        return MISSING_VALUE
    u_stddev = _population_stddev(u_values)
    v_stddev = _population_stddev(v_values)
    if not math.isfinite(u_stddev) or not math.isfinite(v_stddev):
        return MISSING_VALUE
    vector_stddev = math.hypot(u_stddev, v_stddev)
    return _clamp_unit_interval(vector_stddev / GFS_WIND_SHEAR_SCALE)


def _estimate_vertical_velocity_variance(values: list[float]) -> float:
    if len(values) < 2:
        return MISSING_VALUE
    stddev = _population_stddev(values)
    if not math.isfinite(stddev):
        return MISSING_VALUE
    return _clamp_unit_interval(stddev / GFS_VERTICAL_VELOCITY_STDDEV_SCALE)


def _normalize_cloud_optical_depth(raw_cloud_optical_depth: float) -> float:
    if not math.isfinite(raw_cloud_optical_depth):
        return MISSING_VALUE
    return _clamp_unit_interval(
        1.0 - math.exp(-(max(0.0, raw_cloud_optical_depth) / GOES_CLOUD_OPTICAL_DEPTH_SCALE))
    )


def _population_stddev(values: list[float]) -> float:
    if len(values) < 2:
        return MISSING_VALUE
    mean_value = sum(values) / len(values)
    variance = sum((value - mean_value) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def _has_cloud_cover_grid(value: object) -> bool:
    return isinstance(value, list) and len(value) >= 2


def _clamp_unit_interval(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _missing_weather_payload() -> dict[str, float]:
    return {key: MISSING_VALUE for key in WEATHER_KEYS}


def _bulk_richardson(records, lat, lon):
    """Dry bulk Ri, 300 to 200 hPa (dimensionless); missing if fields absent."""
    t0, t1 = [_extract_nearest_value(records, lat, lon, "TMP", {level}) for level in ("300 mb", "200 mb")]
    u0, u1 = [_extract_nearest_value(records, lat, lon, "UGRD", {level}) for level in ("300 mb", "200 mb")]
    v0, v1 = [_extract_nearest_value(records, lat, lon, "VGRD", {level}) for level in ("300 mb", "200 mb")]
    if not all(math.isfinite(v) for v in (t0,t1,u0,u1,v0,v1)) or min(t0,t1) <= 0:
        return MISSING_VALUE
    dz = 287.05 * (t0+t1)/2 / 9.80665 * math.log(300/200)
    theta0, theta1 = t0*(1000/300)**0.286, t1*(1000/200)**0.286
    return 9.80665 * dz * (theta1-theta0) / ((theta0+theta1)/2 * max(0.01, (u1-u0)**2+(v1-v0)**2))

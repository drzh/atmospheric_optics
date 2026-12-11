"""Optional 3 km HRRR guidance and phase-screened MRMS radar rain rates."""

from __future__ import annotations

import gzip
import logging
import math
import re
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock

import requests

from weather_sources import snapshots

LOGGER = logging.getLogger(__name__)
HRRR_URL = "https://nomads.ncep.noaa.gov/cgi-bin/filter_hrrr_2d.pl"
MRMS_BUCKET = "noaa-mrms-pds"
MRMS_MAX_AGE = timedelta(minutes=12)
MRMS_LOCK = Lock()
MRMS_RAIN_FLAGS = {1, 6, 10, 91, 96}
MRMS_KNOWN_FLAGS = MRMS_RAIN_FLAGS | {0, 3, 7}
MRMS_FILENAME_TIME = re.compile(r"_(\d{8}-\d{6})\.grib2\.gz$")
REGIONAL_ERRORS = (
    snapshots.WeatherDataUnavailable, requests.RequestException, OSError,
    ValueError, subprocess.SubprocessError, ImportError,
)


def hrrr_snapshot(lat: float, lon: float, target_time: datetime, now: datetime) -> snapshots.WeatherSnapshot | None:
    if not (21 <= lat <= 53 and -128 <= lon <= -60):
        return None
    valid_time = target_time.replace(minute=0, second=0, microsecond=0)
    for age_hours in (1, 2):
        cycle = min(valid_time, now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=age_hours))
        lead = int((valid_time - cycle).total_seconds() // 3600)
        if not 0 <= lead <= 18:
            continue
        try:
            return _hrrr_hour(lat, lon, cycle, lead)
        except REGIONAL_ERRORS as exc:
            LOGGER.debug("HRRR %s f%02d unavailable: %s", cycle, lead, exc)
    return None


@lru_cache(maxsize=256)
def _hrrr_hour(lat: float, lon: float, cycle: datetime, lead: int) -> snapshots.WeatherSnapshot:
    request = snapshots.GfsRequest(cycle.strftime("%Y%m%d"), cycle.hour, lead)
    params = {
        "dir": f"/hrrr.{cycle:%Y%m%d}/conus",
        "file": f"hrrr.t{cycle:%H}z.wrfsfcf{lead:02}.grib2",
        "subregion": "",
        "leftlon": f"{lon - 0.09:.3f}",
        "rightlon": f"{lon + 0.09:.3f}",
        "toplat": f"{lat + 0.07:.3f}",
        "bottomlat": f"{lat - 0.07:.3f}",
    }
    for variable in ("PRATE", "CRAIN", "TCDC", "LCDC", "MCDC", "HCDC"):
        params[f"var_{variable}"] = "on"
    for level in ("surface", "entire_atmosphere", "low_cloud_layer", "middle_cloud_layer", "high_cloud_layer"):
        params[f"lev_{level}"] = "on"
    response = requests.get(HRRR_URL, params=params, timeout=8)
    response.raise_for_status()
    if not response.content.startswith(b"GRIB"):
        raise snapshots.WeatherDataUnavailable("HRRR did not return a GRIB subset.")
    records = snapshots._convert_grib_to_records(response.content, request, lat, lon)
    weather = snapshots._extract_weather_payload(records, lat, lon)
    keys = (
        "precipitation", "rain_phase_confirmed", "cloud_cover_high", "cloud_cover_mid",
        "cloud_cover_low", "cloud_cover_total", "cloud_cover_grid", "total_cloud_cover_grid",
    )
    fields = {
        key: weather[key] for key in keys
        if (bool(weather[key]) if isinstance(weather[key], list) else math.isfinite(weather[key]))
    }
    if not fields:
        raise snapshots.WeatherDataUnavailable("HRRR subset had no supported fields.")
    source = snapshots.SourceAttribution("hrrr", snapshots._format_gfs_source_timestamp(request))
    return snapshots.WeatherSnapshot(fields, (source,))


def mrms_rain(lat: float, lon: float, target_time: datetime) -> tuple[float, str] | None:
    if not (20.005 <= lat <= 54.995 and -129.995 <= lon <= -60.005):
        return None
    target = min(datetime.now(timezone.utc), target_time)
    try:
        with MRMS_LOCK:
            pair = _mrms_pair(target.replace(minute=target.minute // 2 * 2, second=0, microsecond=0))
            if pair is None:
                return None
            stamp, rate_grid, phase_grid = pair
            rate, phase = rate_grid(lat, lon), phase_grid(lat, lon)
        if not (0 <= rate < 1000 and phase in MRMS_KNOWN_FLAGS):
            return None
        return rate if phase in MRMS_RAIN_FLAGS else 0.0, stamp.isoformat().replace("+00:00", "Z")
    except REGIONAL_ERRORS as exc:
        LOGGER.debug("MRMS rain unavailable: %s", exc)
        return None


def _mrms_keys(product: str, target: datetime) -> dict[datetime, str]:
    candidates = {}
    for hour in {target, target - MRMS_MAX_AGE}:
        name = f"{product}_00.00"
        prefix = f"CONUS/{name}/{hour:%Y%m%d}/MRMS_{name}_{hour:%Y%m%d-%H}"
        for key in snapshots._list_s3_keys(MRMS_BUCKET, prefix):
            match = MRMS_FILENAME_TIME.search(key)
            if match:
                stamp = datetime.strptime(match[1], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
                if target - MRMS_MAX_AGE <= stamp <= target:
                    candidates[stamp] = key
    return candidates


@lru_cache(maxsize=1)
def _mrms_pair(target: datetime):
    rates = _mrms_keys("PrecipRate", target)
    phases = _mrms_keys("PrecipFlag", target)
    shared = rates.keys() & phases.keys()
    if not shared:
        return None
    stamp = max(shared)
    return stamp, _mrms_grid(rates[stamp]), _mrms_grid(phases[stamp])


@lru_cache(maxsize=2)
def _mrms_grid(key: str):
    import numpy as np

    response = requests.get(f"https://{MRMS_BUCKET}.s3.amazonaws.com/{key}", timeout=10)
    response.raise_for_status()
    with tempfile.TemporaryDirectory() as directory:
        grib = Path(directory) / "mrms.grib2"
        binary = Path(directory) / "mrms.bin"
        grib.write_bytes(gzip.decompress(response.content))
        result = subprocess.run(
            [
                snapshots._resolve_wgrib2(), str(grib), "-order", "we:sn", "-grid",
                "-no_header", "-bin", str(binary),
            ],
            capture_output=True, text=True, check=True, timeout=15,
        )
        dimensions = re.search(r"lat-lon grid:\((\d+) x (\d+)\)", result.stdout)
        axes = re.findall(r"\b(?:lat|lon) ([-.\d]+) to ([-.\d]+) by ([-.\d]+)", result.stdout)
        if not dimensions or len(axes) != 2:
            raise snapshots.WeatherDataUnavailable("Unexpected MRMS grid geometry.")
        nx, ny = map(int, dimensions.groups())
        (south, dy), (west, dx) = [
            (min(float(start), float(end)), float(step)) for start, end, step in axes
        ]
        if binary.stat().st_size != nx * ny * 4 or min(dx, dy) <= 0:
            raise snapshots.WeatherDataUnavailable("Unexpected MRMS grid size.")
        values = np.memmap(binary, dtype=np.float32, mode="r", shape=(ny, nx))

    def sample(lat: float, lon: float) -> float:
        x, y = round(((lon % 360) - west) / dx), round((lat - south) / dy)
        return float(values[y, x]) if 0 <= x < nx and 0 <= y < ny else math.nan

    return sample

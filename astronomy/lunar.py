"""Approximate lunar position and illumination calculations."""

from __future__ import annotations

import math
from datetime import datetime

from astronomy.solar import (
    _julian_century,
    _julian_day,
    _normalize_time,
    _validate_coordinates,
)


def get_lunar_position(lat: float, lon: float, time: datetime) -> dict[str, float]:
    """Return approximate lunar elevation, azimuth, and illumination fraction."""

    _validate_coordinates(lat, lon)
    moment = _normalize_time(time)
    days_since_j2000 = _julian_day(moment) - 2451543.5

    ascending_node = math.radians((125.1228 - (0.0529538083 * days_since_j2000)) % 360.0)
    inclination = math.radians(5.1454)
    argument_of_perigee = math.radians((318.0634 + (0.1643573223 * days_since_j2000)) % 360.0)
    eccentricity = 0.0549
    mean_anomaly = math.radians((115.3654 + (13.0649929509 * days_since_j2000)) % 360.0)

    eccentric_anomaly = _solve_kepler(mean_anomaly, eccentricity)
    orbital_x = math.cos(eccentric_anomaly) - eccentricity
    orbital_y = math.sin(eccentric_anomaly) * math.sqrt(1.0 - (eccentricity**2))
    true_anomaly = math.atan2(orbital_y, orbital_x)
    radius = math.hypot(orbital_x, orbital_y)

    ecliptic_x = radius * (
        (math.cos(ascending_node) * math.cos(true_anomaly + argument_of_perigee))
        - (math.sin(ascending_node) * math.sin(true_anomaly + argument_of_perigee) * math.cos(inclination))
    )
    ecliptic_y = radius * (
        (math.sin(ascending_node) * math.cos(true_anomaly + argument_of_perigee))
        + (math.cos(ascending_node) * math.sin(true_anomaly + argument_of_perigee) * math.cos(inclination))
    )
    ecliptic_z = radius * math.sin(true_anomaly + argument_of_perigee) * math.sin(inclination)

    lunar_longitude = math.atan2(ecliptic_y, ecliptic_x)
    lunar_latitude = math.atan2(ecliptic_z, math.hypot(ecliptic_x, ecliptic_y))
    lunar_longitude, lunar_latitude, distance = _perturb_orbit(
        lunar_longitude, lunar_latitude, radius, mean_anomaly, ascending_node,
        argument_of_perigee, days_since_j2000,
    )
    obliquity = math.radians(_mean_obliquity(moment))
    x = math.cos(lunar_longitude) * math.cos(lunar_latitude)
    y = math.sin(lunar_longitude) * math.cos(lunar_latitude)
    z = math.sin(lunar_latitude)
    ra = math.atan2(y * math.cos(obliquity) - z * math.sin(obliquity), x)
    declination = math.asin(y * math.sin(obliquity) + z * math.cos(obliquity))
    hour_angle = math.radians(_local_sidereal_time_degrees(moment, lon)) - ra
    elevation, azimuth = _topocentric_position(math.radians(lat), hour_angle, declination, distance)
    apparent_elevation = elevation + _refraction(elevation)

    solar_longitude = math.radians(_solar_apparent_longitude_degrees(moment))
    elongation = math.acos(
        max(
            -1.0,
            min(
                1.0,
                (math.cos(lunar_latitude) * math.cos(lunar_longitude - solar_longitude)),
            ),
        )
    )
    phase = 0.5 * (1.0 - math.cos(elongation))

    return {
        "elevation": apparent_elevation,
        "geometric_elevation": elevation,
        "azimuth": azimuth,
        "airmass": optical_airmass(apparent_elevation),
        "phase": phase,
        "illuminance": relative_moonlight(phase),
    }


def _perturb_orbit(longitude, latitude, radius, lunar_anomaly, node, perigee, days):
    """Apply the leading solar perturbations in Schlyter's low-precision ephemeris."""
    solar_anomaly = math.radians((356.0470 + 0.9856002585 * days) % 360)
    solar_mean_longitude = solar_anomaly + math.radians(282.9404 + 4.70935e-5 * days)
    lunar_mean_longitude = lunar_anomaly + node + perigee
    m = lunar_anomaly
    d = lunar_mean_longitude - solar_mean_longitude
    f = lunar_mean_longitude - node
    sin, cos = math.sin, math.cos
    longitude_delta = (
        -1.274 * sin(m - 2*d) + 0.658 * sin(2*d) - 0.186 * sin(solar_anomaly)
        - 0.059 * sin(2*m - 2*d) - 0.057 * sin(m - 2*d + solar_anomaly)
        + 0.053 * sin(m + 2*d) + 0.046 * sin(2*d - solar_anomaly)
        + 0.041 * sin(m - solar_anomaly) - 0.035 * sin(d)
        - 0.031 * sin(m + solar_anomaly) - 0.015 * sin(2*f - 2*d)
        + 0.011 * sin(m - 4*d)
    )
    latitude_delta = (
        -0.173 * sin(f - 2*d) - 0.055 * sin(m - f - 2*d)
        - 0.046 * sin(m + f - 2*d) + 0.033 * sin(f + 2*d) + 0.017 * sin(2*m + f)
    )
    distance = 60.2666 * radius - 0.58 * cos(m - 2*d) - 0.46 * cos(2*d)
    return longitude + math.radians(longitude_delta), latitude + math.radians(latitude_delta), distance


def _topocentric_position(latitude, hour_angle, declination, distance):
    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    eccentricity_squared = 0.00669438  # WGS84
    normal = 1 / math.sqrt(1 - eccentricity_squared * sin_lat**2)
    x = distance * math.cos(declination) * math.cos(hour_angle) - normal * cos_lat
    y = -distance * math.cos(declination) * math.sin(hour_angle)
    z = distance * math.sin(declination) - normal * (1 - eccentricity_squared) * sin_lat
    up = x * cos_lat + z * sin_lat
    north = -x * sin_lat + z * cos_lat
    elevation = math.degrees(math.atan2(up, math.hypot(north, y)))
    azimuth = math.degrees(math.atan2(y, north)) % 360
    return elevation, azimuth


def _refraction(elevation: float) -> float:
    """Standard sea-level Saemundsson correction, tapered below -1 degree."""
    if elevation <= -2 or elevation >= 90:
        return 0.0
    altitude = max(-1.0, elevation)
    angle = math.radians(altitude + 10.3 / (altitude + 5.11))
    return max(0.0, 1.02 / (60 * math.tan(angle))) * min(1.0, elevation + 2)


def optical_airmass(elevation: float) -> float:
    if not 0 <= elevation <= 90:
        return math.nan
    # Kasten and Young (1989) use apparent elevation.
    return 1 / (math.sin(math.radians(elevation)) + 0.50572 * (elevation + 6.07995)**-1.6364)


def _solve_kepler(mean_anomaly: float, eccentricity: float) -> float:
    eccentric_anomaly = mean_anomaly
    for _ in range(8):
        delta = (
            eccentric_anomaly
            - (eccentricity * math.sin(eccentric_anomaly))
            - mean_anomaly
        ) / (1.0 - (eccentricity * math.cos(eccentric_anomaly)))
        eccentric_anomaly -= delta
        if abs(delta) < 1.0e-8:
            break
    return eccentric_anomaly


def _mean_obliquity(moment: datetime) -> float:
    julian_century = _julian_century(moment)
    seconds = 21.448 - julian_century * (
        46.815 + julian_century * (0.00059 - (julian_century * 0.001813))
    )
    return 23.0 + ((26.0 + (seconds / 60.0)) / 60.0)


def _local_sidereal_time_degrees(moment: datetime, lon: float) -> float:
    julian_day = _julian_day(moment)
    julian_century = (julian_day - 2451545.0) / 36525.0
    greenwich_sidereal = (
        280.46061837
        + (360.98564736629 * (julian_day - 2451545.0))
        + (0.000387933 * (julian_century**2))
        - ((julian_century**3) / 38710000.0)
    )
    return (greenwich_sidereal + lon) % 360.0


def _solar_apparent_longitude_degrees(moment: datetime) -> float:
    julian_century = _julian_century(moment)
    mean_longitude = (280.46646 + (julian_century * (36000.76983 + (julian_century * 0.0003032)))) % 360.0
    mean_anomaly = math.radians(357.52911 + (julian_century * (35999.05029 - (0.0001537 * julian_century))))
    equation_of_center = (
        math.sin(mean_anomaly) * (1.914602 - (julian_century * (0.004817 + (0.000014 * julian_century))))
        + (math.sin(2.0 * mean_anomaly) * (0.019993 - (0.000101 * julian_century)))
        + (math.sin(3.0 * mean_anomaly) * 0.000289)
    )
    true_longitude = mean_longitude + equation_of_center
    omega = 125.04 - (1934.136 * julian_century)
    return true_longitude - 0.00569 - (0.00478 * math.sin(math.radians(omega)))


def relative_moonlight(phase: float) -> float:
    """Relative full-Moon brightness from phase-angle magnitude law."""
    alpha = math.degrees(math.acos(max(-1.0, min(1.0, 2.0 * phase - 1.0))))
    return 10.0 ** (-0.4 * (0.026 * alpha + 4e-9 * alpha**4))

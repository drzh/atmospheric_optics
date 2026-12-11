from datetime import datetime, timezone

import pytest

from astronomy.lunar import get_lunar_position


def test_apparent_moon_near_setting_matches_topocentric_horizons_geometry():
    moment = datetime(2026, 12, 11, 0, 30, tzinfo=timezone.utc)
    lunar = get_lunar_position(32.8, -96.8, moment)
    # JPL Horizons target 301, airless geodetic observer at sea level.
    assert lunar["geometric_elevation"] == pytest.approx(0.987601, abs=0.06)
    assert lunar["azimuth"] == pytest.approx(236.613686, abs=0.06)
    assert lunar["elevation"] > lunar["geometric_elevation"]
    assert lunar["airmass"] > 20

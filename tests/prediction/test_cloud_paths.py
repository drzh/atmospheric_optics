from datetime import datetime, timedelta, timezone

from prediction.cloud_paths import project_cloud_evidence


def test_nowcast_backtracks_wind_and_traces_toward_light_source():
    reference = datetime(2026, 4, 7, 2, 0, tzinfo=timezone.utc)
    weather = {
        "goes_timestamp": "20260407 015000z", "surface_height_m": 0,
        "goes_cloud_cover_low": 0.1, "cloud_cover_low": 0.1,
        "wind_u_low": 10, "wind_v_low": 0,
    }
    samples = []

    def load(lat, lon):
        samples.append((lat, lon))
        return {**weather, "goes_cloud_cover_low": 0.8 if lon < -96 else 0.3}

    result = project_cloud_evidence(
        weather, 33, -96, reference + timedelta(minutes=15), reference,
        {"elevation": 4, "azimuth": 90}, load, trace_source_path=True,
    )
    assert samples[0][1] < -96 < samples[1][1]
    assert result["cloud_cover_low"] == 0.8
    assert result["source_cloud_cover_low"] == 0.3
    assert result["cloud_advection_minutes"] == 25
    assert result["source_path_samples"] == 1
    assert weather["cloud_cover_low"] == 0.1

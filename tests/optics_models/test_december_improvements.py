"""Controlled physical regressions based on cases A-H in the December review."""
import math
from datetime import datetime, timezone

import pytest

from features.extraction import compute_features
from optics_models.halo import predict_halo, predict_parhelia
from optics_models.corona import predict_solar_corona
from optics_models.rainbow import predict_rainbow
from optics_models.scattering import predict_crepuscular_rays
from prediction.pipeline import predict_all
from prediction.spatial_sampling import SpatialSample, antisolar_rain_context
from prediction.verification import label, report
from weather_sources.snapshots import WeatherSnapshot, SourceAttribution, _estimate_ice_presence_signal, _extract_weather_payload, GribRecord


def features(weather, elevation=30):
    return compute_features(weather, {"elevation": elevation, "azimuth": 180})


def test_a_textbook_halo_and_b_zero_ice():
    base = {"cloud_cover_high": .9, "cloud_optical_depth": 1, "ice_250mb": _estimate_ice_presence_signal(2e-5), "temp_250": -45}
    assert predict_halo(features(base)) > .5
    assert _estimate_ice_presence_signal(0) == 0
    model = {"cloud_cover_high": .9, "condensate_proxy": .2, "temp_250": -45}
    assert predict_halo(features({**model, "ice_250mb": 0})) == 0
    assert predict_halo(features({**model, "ice_250mb": 1e-3})) > 0
    assert predict_halo(features({**model, "ice_phase": 0})) == 0


def test_c_depth_peak_and_d_flat_halo_geometry():
    base = {"cloud_cover_high": .9, "temp_250": -45}
    scores = [predict_halo(features({**base, "cloud_optical_depth": tau})) for tau in (0, .5, 1, 50)]
    assert scores[0] == 0 and scores[1] > scores[2] > scores[3]
    assert scores[3] < 1e-10
    for elevation in (20, 45, 60):
        f = features({**base, "cloud_optical_depth": .5}, elevation)
        assert predict_halo(f, return_components=True).geometry == 1
    assert predict_parhelia(features({**base, "cloud_optical_depth": .5}, 61)) == 0


def test_e_thick_cloud_and_f_low_overcast():
    base = {"precipitation": 1, "cloud_cover_high": 0}
    assert predict_rainbow(features({**base, "cloud_optical_depth": 50}, 20)) < 1e-8
    assert predict_rainbow(features({**base, "cloud_cover_total": 1, "humidity_250": 30}, 20)) == 0
    assert predict_rainbow(features({**base, "cloud_cover_low": 1, "cloud_optical_depth": 0}, 20)) == 0
    assert predict_rainbow(features({**base, "cloud_optical_depth": 0}, 20)) > .8


def test_g_unknown_grid_not_optimal_and_h_broken_low_cloud():
    base = {"cloud_optical_depth": .12, "cloud_cover_total": .5, "cloud_cover_high": 0}
    assert predict_solar_corona(features(base)) < predict_solar_corona(features({**base, "cloud_cover_grid": [0.5,0.5]}))
    f = features({**base, "cloud_optical_depth": .02, "total_cloud_cover_grid": [0,1], "cloud_cover_low": .5}, 6)
    assert predict_crepuscular_rays(f) > .3
    assert predict_crepuscular_rays({**f, "cloud_cover_total": 0}) == 0


def test_directional_rain_and_dry_sector():
    samples = [SpatialSample(0,0,0,0,0), SpatialSample(0,0,0,10,10), SpatialSample(0,0,0,-10,10)]
    f = features({"precipitation": 0, "cloud_optical_depth": 0}, 20)
    assert predict_rainbow({**f, **antisolar_rain_context(samples, [0,2,0],180)}) > .8
    assert predict_rainbow({**f, "precipitation": 2, **antisolar_rain_context(samples,[2,0,2],180)}) == 0


def test_gfs_rate_and_richardson():
    rows = [GribRecord("", "", v, l, 0, 0, n) for v,l,n in [("PRATE","surface",.001),("APCP","surface",99),("LCDC","low cloud layer",100),("TMP","300 mb",240),("TMP","200 mb",220),("UGRD","300 mb",0),("UGRD","200 mb",30),("VGRD","300 mb",0),("VGRD","200 mb",0)]]
    weather = _extract_weather_payload(rows,0,0)
    assert weather["precipitation"] == pytest.approx(3.6)
    assert weather["cloud_cover_low"] == 1
    assert math.isfinite(weather["richardson_number"])
    assert features({**weather, "richardson_number": .05})["plate_alignment"] == pytest.approx(.2)


def test_journal_outcomes_and_metrics(tmp_path, monkeypatch):
    db = tmp_path / "journal.sqlite"
    monkeypatch.setenv("ATMOSPHERIC_OPTICS_JOURNAL", str(db))
    monkeypatch.setattr("prediction.pipeline.get_weather_snapshot", lambda *a, **k: WeatherSnapshot({"cloud_optical_depth": .5, "cloud_cover_high": .9,"temp_250": -45},(SourceAttribution("gfs","test"),)))
    monkeypatch.setattr("prediction.pipeline.get_solar_position", lambda *a: {"elevation":30,"azimuth":180})
    kwargs = dict(lat=32,lon=-96,illumination="solar",phenomena=("halo",),lightweight=True,time_window_hours=(0,),at_time=datetime(2026,12,10,tzinfo=timezone.utc))
    a,b,c = (predict_all(**kwargs) for _ in range(3))
    label(db,a["run_id"],"halo","seen",look_reason="scheduled")
    label(db,b["run_id"],"halo","looked_not_seen",look_reason="scheduled")
    label(db,c["run_id"],"halo","did_not_look",look_reason="scheduled")
    stats = report(db)[0]
    assert stats["samples"] == 3 and stats["labels"] == 2
    assert stats["roc_auc"] == .5 and stats["average_precision"] == .5
    assert stats["group"][1:3] == (32,-96)

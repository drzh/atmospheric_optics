import json
import sqlite3
from datetime import datetime, timezone

import pytest

from prediction import pipeline, verification
from weather_sources.snapshots import SourceAttribution, WeatherSnapshot


def test_journal_replays_fractional_slots_and_evaluates_a_temporal_holdout(monkeypatch, tmp_path):
    database = tmp_path / "journal.sqlite"
    monkeypatch.setenv("ATMOSPHERIC_OPTICS_JOURNAL", str(database))

    def solar(lat, lon, at_time):
        return {"elevation": 30.0 if at_time.hour == 19 else -10.0, "azimuth": 135.0}

    def weather(lat, lon, at_time, **kwargs):
        return WeatherSnapshot({
            "cloud_cover_high": 0.5,
            "cloud_optical_depth": 1.0 if at_time.day % 2 else 0.0,
            "ice_phase": 0.8,
            "cloud_cover_low": 0.0,
            "cloud_cover_mid": 0.0,
        }, (SourceAttribution("goes-east", "test"),))

    monkeypatch.setattr(pipeline, "get_solar_position", solar)
    monkeypatch.setattr(pipeline, "get_weather_snapshot", weather)
    identifiers = []
    for day, hour in ((1, 19), (2, 19), (3, 19), (3, 6)):
        result = pipeline.predict_all(
            32.8001, -96.8001, at_time=datetime(2026, 12, day, hour, tzinfo=timezone.utc),
            mode="forecast", time_window_hours=(0, 0.25, 0.5), lightweight=True,
            illumination="solar", phenomena=("halo",),
        )
        assert [item["label"] for item in result["phenomena"][0]["timeline"]] == ["now", "0.25h", "0.5h"]
        identifiers.append(result["run_id"])

    # A single journal can contain runs from both storage formats.
    with sqlite3.connect(database) as connection:
        run_id = identifiers[0]
        payload, storage_type = connection.execute(
            "SELECT payload, typeof(payload) FROM runs WHERE id = ?", (run_id,),
        ).fetchone()
        assert storage_type == "blob"
        connection.execute(
            "UPDATE runs SET payload = ? WHERE id = ?", (json.dumps(verification._decode_payload(payload)), run_id),
        )
    labels = tmp_path / "camera.csv"
    labels.write_text(
        "run_id,phenomenon,outcome,source\n"
        f"{identifiers[0]},halo,seen,camera reviewed\n"
        f"{identifiers[1]},halo,looked_not_seen,visual\n"
        f"{identifiers[2]},halo,seen,camera reviewed\n"
        f"{identifiers[3]},halo,looked_not_seen,camera reviewed\n",
        encoding="utf-8",
    )
    assert verification.import_labels(database, labels) == 4

    def no_network(*args, **kwargs):
        raise AssertionError("Replay accessed live weather.")

    monkeypatch.setattr(pipeline, "get_weather_snapshot", no_network)
    replayed = verification.replay(database, identifiers[0])
    assert replayed["current_score_deltas"] == {"halo": 0}
    assert verification.replay(database, identifiers[1])["current_score_deltas"] == {"halo": 0}
    assert "run_id" not in replayed["prediction"]
    [held_out] = verification.report(
        database, held_out_from=datetime(2026, 12, 3, tzinfo=timezone.utc),
    )
    assert held_out["training_labels"] == 2
    assert held_out["labels"] == 1
    assert held_out["climatology_brier"] == pytest.approx(0.25)
    assert held_out["thin_cloud_baseline"]["brier"] == 0.0
    assert held_out["calibrated_metrics"]["brier"] == 0.0
    [cutoff] = verification.alert_thresholds(database)
    assert cutoff["samples"] == 3
    assert cutoff["model_revision"] == result["model_revision"]

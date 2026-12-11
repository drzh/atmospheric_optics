from dataclasses import replace
from datetime import datetime, timezone
import json
import math

import pytest

from optics_models.halo import predict_parhelia
from prediction.decision_evidence import aggregate_evidence, point_evidence
from prediction.pipeline import SUPPORTED_PHENOMENA, predict_all
from prediction.thresholds import DEFAULT_POLICY_PATH, GateEvidence, ThresholdSnapshot, evaluate_threshold, load_policy
from weather_sources.snapshots import SourceAttribution, WeatherSnapshot


def test_policy_has_all_priors_and_applies_override_precedence(tmp_path):
    path = tmp_path / "thresholds.json"
    data = json.loads(DEFAULT_POLICY_PATH.read_text())
    data["overrides"] = [
        {"phenomenon": "halo", "mode": "observed", "thresholds": {"fixed_alert": .5}},
        {"phenomenon": "halo", "mode": "observed", "site": "field-a", "thresholds": {"fixed_alert": .6}},
        {"phenomenon": "halo", "mode": "observed", "lead_hours": 1, "thresholds": {"fixed_alert": .55}},
        {"phenomenon": "halo", "mode": "observed", "site": "field-a", "lead_hours": 1, "thresholds": {"fixed_alert": .65}},
    ]
    path.write_text(json.dumps(data))
    policy = load_policy(path)
    assert set(policy.phenomena) == set(SUPPORTED_PHENOMENA)
    assert policy.resolve("halo", "field-a", "forecast", 1).fixed_alert == .45
    assert policy.resolve("halo", "field-a", "observed", 0).fixed_alert == .6
    assert policy.resolve("halo", "field-b", "observed", 1).fixed_alert == .55
    assert policy.resolve("halo", "field-a", "observed", 1).fixed_alert == .65
    data["overrides"][-1]["thresholds"]["fixed_alert"] = math.nan
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_policy(path)
    data["model_revision"] = "wrong"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="model revision"):
        load_policy(path)


def test_decisions_preserve_precision_and_separate_quality_from_score():
    policy = load_policy()
    options = policy.phenomena["halo"]
    gates = GateEvidence(True, True, True, .8, .7, .9)
    evaluate = lambda score, evidence=gates, mode="fixed": evaluate_threshold(score, evidence, options, mode)
    assert evaluate(.44999)["level"] == "watch"
    assert evaluate(.45)["notification_eligible"]
    assert evaluate(.91, replace(gates, geometry_eligible=False))["reason_codes"] == ["geometry_blocked"]
    assert evaluate(.91, replace(gates, required_ingredient=False))["reason_codes"] == ["required_ingredient_absent"]
    assert evaluate(.91, replace(gates, essential_input=False))["level"] == "watch"
    low_quality = evaluate(.61, replace(gates, input_quality=.599))
    assert low_quality["level"] == "watch"
    assert low_quality["score"] == .61
    assert evaluate(0)["level"] == "none"
    assert not evaluate(1e-10)["gates_allow_notification"]
    assert evaluate(math.nan)["reason_codes"] == ["invalid_score"]
    assert evaluate(.91, mode="disabled")["reason_codes"] == ["policy_disabled"]
    assert evaluate(.91, mode="hybrid")["fallback_reason"] == "insufficient_calibration"
    assert not evaluate(.91, mode="adaptive")["notification_eligible"]
    assert evaluate(.91, mode="adaptive")["effective_method"] == "fixed"
    strict = replace(options, min_visibility=.95)
    assert evaluate_threshold(.91, gates, strict, "fixed")["level"] == "watch"


def test_snapshot_floors_and_diagnostic_adaptive():
    policy = load_policy()
    low_tail = ThresholdSnapshot("id", "as-of", "cohort", 90, watch_value=.10, alert_value=.15)
    gates = GateEvidence(True, True, True, .8)
    options = policy.phenomena["halo"]
    decision = evaluate_threshold(.30, gates, options, "hybrid", low_tail, skill={"status": "passed", "threshold": .30})
    assert (decision["watch_threshold"], decision["alert_threshold"], decision["level"]) == (.25, .30, "alert")
    assert decision["reference"]["alert_quantile"] == .97
    diagnostic = evaluate_threshold(.16, gates, options, "adaptive", low_tail, skill={"status": "passed", "threshold": .15})
    assert diagnostic["level"] == "alert"
    assert not diagnostic["notification_eligible"]
    failed = evaluate_threshold(.6, gates, options, "hybrid", low_tail, skill={"status": "no_positive_holdout_skill"})
    assert failed["effective_method"] == "fixed"
    assert failed["alert_threshold"] == .45
    assert failed["fallback_reason"] == "no_positive_holdout_skill"


def test_spatial_gates_use_the_scoring_contributor_and_real_antisource_rain():
    unknown = GateEvidence(True, None, False)
    viable = GateEvidence(True, True, True, physical_support=.7, visibility=.9)
    assert aggregate_evidence([unknown, viable], [0, .8], [1, 1]).essential_input
    assert not aggregate_evidence([unknown, viable], [.1, .8], [1, 1]).essential_input
    opts = {"source_elevation": 61.0, "ice_presence": 1.0, "thin_cirrus": 1.0}
    assert predict_parhelia(opts, return_components=True).geometry_eligible is False
    opts["source_elevation"] = 60.9
    assert predict_parhelia(opts, return_components=True).geometry_eligible is True
    from optics_models.rainbow import predict_rainbow

    sky = {"source_elevation": 20, "source_visible": 1, "precipitation": 5,
           "source_cloud_cover_low": 0.0, "source_cloud_cover_mid": 0.0}
    assert not point_evidence("rainbow", predict_rainbow(sky, return_components=True), sky, {"cloud_optical_depth": 0.0}).essential_input
    sky.update(antisolar_precipitation=0.0, antisolar_rain_samples=1)
    dry = point_evidence("rainbow", predict_rainbow(sky, return_components=True), sky, {"cloud_optical_depth": 0.0})
    assert dry.essential_input and dry.required_ingredient is False


def test_pipeline_keeps_legacy_scores_and_builds_slot_specific_gates(monkeypatch):
    from prediction import pipeline

    moment = datetime(2026, 12, 10, 18, tzinfo=timezone.utc)
    monkeypatch.setattr(pipeline, "get_solar_position", lambda lat, lon, when: {
        "elevation": 30.0 if when == moment else -10.0, "azimuth": 90.0,
    })

    def provider(*args, **kwargs):
        return WeatherSnapshot({
            "cloud_cover_high": .8, "cloud_cover_low": 0.0, "cloud_cover_mid": 0.0,
            "ice_phase": 1.0, "cloud_optical_depth": .5,
        }, (SourceAttribution("goes-east", "example"),))

    args = (32, -96)
    kwargs = dict(
        at_time=moment, lightweight=True, time_window_hours=(0, 1), phenomena=("halo",),
        illumination="solar", _snapshot_provider=provider,
    )
    base = predict_all(*args, **kwargs)
    decision = predict_all(*args, **kwargs, threshold_mode="hybrid")
    old, new = base["phenomena"][0], decision["phenomena"][0]
    assert new["current"]["probability"] == old["current"]["probability"]
    assert new["peak"]["probability"] == old["peak"]["probability"]
    assert new["current"]["decision"]["notification_eligible"]
    assert "debug" not in new["current"]
    assert new["timeline"][1]["decision"]["reason_codes"] == ["geometry_blocked"]
    assert new["timeline"][1]["probability"] == 0.0
    assert new["peak"]["decision"]["valid_at"] == new["peak"]["time"]

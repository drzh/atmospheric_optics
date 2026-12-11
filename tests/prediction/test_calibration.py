from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import sqlite3

from prediction import calibration
from prediction.threshold_history import ThresholdCohort, _ensure_schema, make_sample, store_samples, utc_text
from prediction.thresholds import GateEvidence, load_policy
from prediction.verification import _connect


START = datetime(2026, 12, 1, 16, tzinfo=timezone.utc)
SPLIT = START + timedelta(days=5)
END = START + timedelta(days=10)
GATES = GateEvidence(True, True, True, .9)


def _policy():
    policy = load_policy()
    return replace(policy, calibration=replace(
        policy.calibration, min_train_positive=2, min_train_negative=2,
        min_holdout_positive=1, min_holdout_negative=1,
    ))


def _cohort(policy, site="one", hours=0, **kwargs):
    base = ThresholdCohort(policy.model_revision, "spatial", site, (30., -95.), "observed", "halo", hours, 60)
    return replace(base, **kwargs)


def _series(cohort):
    return [
        calibration.CalibrationCase(
            cohort, START + timedelta(days=day) - timedelta(hours=cohort.lead_hours),
            START + timedelta(days=day), .9 if day % 2 else .1, day % 2, GATES, str(day),
        )
        for day in range(10)
    ]


def test_calibration_selects_finest_pool_with_enough_labels_and_reports_skill():
    policy = _policy()
    target = _cohort(policy)
    cases = _series(target)
    result = calibration.assess_calibration(cases, target, policy, held_out_from=SPLIT)
    assert result.level == "site_and_lead_bucket"
    assert result.brier_skill == 1.0
    assert len(result.holdout) == 5

    across_sites = calibration.assess_calibration(
        _series(_cohort(policy, site="two", hours=1)), target, policy, held_out_from=SPLIT,
    )
    assert across_sites.level == "lead_bucket"
    across_leads = calibration.assess_calibration(
        _series(_cohort(policy, site="two", hours=10)), target, policy, held_out_from=SPLIT,
    )
    assert across_leads.level == "phenomenon_and_mode"
    incompatible = _series(_cohort(policy, model_revision="old")) + _series(_cohort(policy, score_profile="light"))
    assert calibration.assess_calibration(incompatible, target, policy, held_out_from=SPLIT).status == "insufficient_class_counts"
    allow_old = replace(policy, calibration=replace(policy.calibration, score_compatible_revisions=("old",)))
    assert calibration.assess_calibration(incompatible, target, allow_old, held_out_from=SPLIT).brier_skill == 1.0


def test_index_pairing_requires_prior_issue_time_matching_site_and_non_alert_look(tmp_path):
    path = tmp_path / "calibration.sqlite"
    policy = _policy()
    observed = _cohort(policy)
    forecast = _cohort(policy, hours=1, weather_mode="forecast")
    with _connect(path) as db:
        _ensure_schema(db)
        for run_id, cohort, issued, valid in (
            ("look", observed, START, START),
            ("forecast", forecast, START - timedelta(hours=1), START + timedelta(seconds=20)),
            ("wrong-time", forecast, START - timedelta(hours=1), START + timedelta(minutes=2)),
            ("wrong-site", replace(forecast, site_id="other"), START - timedelta(hours=1), START),
            ("hindsight", forecast, START + timedelta(seconds=30), START),
        ):
            store_samples(db, run_id, [
                make_sample(cohort, issued, valid, .7, {"score": .7, "gates": asdict(GATES)}, [], scheduled=True)
            ])
        db.execute("INSERT INTO outcomes VALUES (?, ?, ?, ?, ?)",
                   ("look", "halo", "seen", "scheduled", utc_text(START + timedelta(hours=1))))
    with sqlite3.connect(path) as db:
        assert calibration.calibration_cases(db, policy, START + timedelta(minutes=45)) == []
        cases = calibration.calibration_cases(db, policy, END)
        assert {case.run_id for case in cases} == {"look", "forecast"}
        db.execute("UPDATE outcomes SET look_reason='alert'")
        assert calibration.calibration_cases(db, policy, END) == []


def test_calibration_report_covers_phenomena_with_no_index(tmp_path):
    from prediction.pipeline import SUPPORTED_PHENOMENA

    path = tmp_path / "empty.sqlite"
    with _connect(path):
        pass
    summary = calibration.calibration_report(path, load_policy(), END)
    assert {item["phenomenon"] for item in summary} == set(SUPPORTED_PHENOMENA)
    assert {item["status"] for item in summary} == {"insufficient_indexed_data"}

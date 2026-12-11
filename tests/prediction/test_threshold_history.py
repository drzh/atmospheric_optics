import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from prediction import threshold_history as history
from prediction.thresholds import GateEvidence, load_policy


def _sample(cohort, issued, score, *, scheduled=True, valid=True):
    from dataclasses import asdict

    return history.make_sample(
        cohort, issued, issued + timedelta(hours=cohort.lead_hours), score,
        {"score": score, "gates": asdict(GateEvidence(True, score > 0, valid, .8))},
        [{"id": "gfs", "timestamp": issued.isoformat()}], scheduled=scheduled,
    )


def _populate(path, rows):
    with sqlite3.connect(path) as connection:
        history._ensure_schema(connection)
        for number, row in enumerate(rows):
            history.store_samples(connection, str(number), [row])


def test_reference_uses_deterministic_cadence_revision_site_mode_lead_and_profile(tmp_path):
    policy = load_policy()
    policy = replace(policy, history=replace(
        policy.history, min_samples=3, min_distinct_eligible_days=2, min_span_days=1,
        min_expected_tail_samples=1, min_positive_samples=2,
    ))
    cohort = history.ThresholdCohort(policy.model_revision, "full", "A", (32., -96.), "observed", "halo", 0, 60)
    issued = datetime(2026, 12, 10, 10, tzinfo=timezone.utc)
    valid = [_sample(cohort, issued - timedelta(days=12, hours=n), .3 + n / 200) for n in range(34)]
    zeros = [_sample(cohort, issued - timedelta(days=20), 0)]
    newest = issued - timedelta(days=2)
    duplicates = [
        _sample(cohort, newest, .97, scheduled=False),
        _sample(cohort, newest + timedelta(minutes=15), .7),
        _sample(cohort, newest + timedelta(minutes=30), .9),
    ]
    excluded = [
        _sample(cohort, issued - timedelta(days=100), .98),
        _sample(cohort, issued, .99),
        _sample(cohort, issued + timedelta(days=1), 1.),
        _sample(cohort, issued - timedelta(days=3), 1., valid=False),
    ] + [
        _sample(replace(cohort, **override), issued - timedelta(days=4), 1.)
        for override in (
            {"site_id": "B"}, {"location": (32.0001, -96.)}, {"weather_mode": "forecast"},
            {"lead_hours": 1}, {"model_revision": "old"}, {"score_profile": "light"}, {"cadence_minutes": 30},
        )
    ]
    db = tmp_path / "journal.db"
    _populate(db, valid + zeros + duplicates + excluded)
    snapshots, fallback = history.load_snapshots(db, [cohort], policy, issued)
    snapshot = snapshots[cohort.key]
    assert fallback is None
    assert snapshot.history_samples == 36
    assert snapshot.positive_samples == 35
    assert snapshot.fallback_reason is None
    assert snapshot.alert_value < .7
    assert snapshot.reference_as_of.startswith("2026-12-10T00:00")
    assert history.load_snapshots(db, [cohort], policy, issued + timedelta(hours=2))[0][cohort.key] == snapshot
    replay = history.threshold_report(db, policy, issued, "hybrid", replay=True)
    [group] = [item for item in replay if item["cohort"] == json.loads(json.dumps(history.asdict(cohort)))]
    assert group["zero_scores"] == 1
    assert group["invalid_or_ineligible"] == 1
    assert "legacy_0.8" in group["workload"]


@pytest.mark.parametrize("phenomenon,count,ready", (
    ("halo", 666, False), ("halo", 667, True), ("crepuscular_rays", 999, False), ("crepuscular_rays", 1000, True),
))
def test_minimum_expected_tail_samples(tmp_path, phenomenon, count, ready):
    policy = load_policy()
    policy = replace(policy, history=replace(policy.history, min_span_days=1, min_distinct_eligible_days=1))
    cohort = history.ThresholdCohort(policy.model_revision, "normal", "A", (32., -96.), "observed", phenomenon, 0, 60)
    issued = datetime(2026, 12, 10, tzinfo=timezone.utc)
    db = tmp_path / "journal.db"
    _populate(db, [
        _sample(cohort, issued - timedelta(hours=i + 1), .25 + i / 5000)
        for i in range(count)
    ])
    references, _ = history.load_snapshots(db, [cohort], policy, issued)
    assert references[cohort.key].fallback_reason == (None if ready else "insufficient_tail_samples")


def test_legacy_backfill_is_read_only_in_dry_run_and_corruption_falls_back(tmp_path):
    policy = load_policy()
    db = tmp_path / "legacy.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE runs (id TEXT PRIMARY KEY, payload TEXT)")
        connection.execute("INSERT INTO runs VALUES ('old', '{}')")
    assert history.backfill(db, dry_run=True)["legacy_unknown_runs"] == 1
    with sqlite3.connect(db) as connection:
        assert not connection.execute("SELECT 1 FROM sqlite_master WHERE name='threshold_samples'").fetchone()
    assert history.backfill(db, dry_run=False)["inserted_samples"] == 0
    read_only = tmp_path / "broken.db"
    read_only.write_text("not a database")
    assert history.load_snapshots(read_only, [], policy, datetime.now(timezone.utc)) == ({}, "history_unavailable")


def test_readiness_counts_span_days_positives_and_flat_histories(tmp_path):
    policy = load_policy()
    history_settings = replace(
        policy.history, min_samples=3, min_positive_samples=1, min_span_days=1,
        min_distinct_eligible_days=2, min_expected_tail_samples=1,
    )
    policy = replace(policy, history=history_settings)
    cohort = history.ThresholdCohort(policy.model_revision, "normal", "A", (32., -96.), "observed", "halo", 0, 60)
    now = datetime(2026, 12, 10, 20, tzinfo=timezone.utc)
    db = tmp_path / "journal.sqlite"
    _populate(db, [
        _sample(cohort, now - timedelta(hours=i + 40), .5)
        for i in range(70)
    ])
    for setting, threshold, reason in (
        ("min_samples", 71, "insufficient_samples"),
        ("min_span_days", 4, "insufficient_span"),
        ("min_distinct_eligible_days", 6, "insufficient_eligible_days"),
        ("min_positive_samples", 71, "insufficient_positive_samples"),
        ("min_expected_tail_samples", 3, "insufficient_tail_samples"),
        ("min_samples", 70, "constant_distribution"),
    ):
        configured = replace(policy, history=replace(history_settings, **{setting: threshold}))
        with sqlite3.connect(db) as connection:
            status = history._build_snapshot(connection, cohort, configured, history._snapshot_time(cohort, policy, now))
        assert status.fallback_reason == reason
    updated = replace(policy, history=replace(history_settings, snapshot_ttl_hours=2))
    assert history.load_snapshots(db, [cohort], updated, now)[0][cohort.key].fallback_reason == "stale_snapshot"


def test_source_freshness_and_concurrent_snapshot_reuse(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    policy = load_policy()
    now = datetime(2026, 12, 10, 20, tzinfo=timezone.utc)
    times = history._source_times([
        {"id": "gfs", "kind": "forecast_model", "timestamp": "20261210 18z f003"},
        {"id": "metar", "kind": "surface_observation", "timestamp": "20261210 1953z"},
        {"id": "mrms", "kind": "radar", "timestamp": "2026-12-10T19:58:00Z"},
    ], now)
    assert [source["age_at_issue_seconds"] for source in times] == [7200, 420, 120]
    assert times[0]["timestamp_basis"] == "model_initialization"
    cohort = history.ThresholdCohort(policy.model_revision, "normal", "A", (32., -96.), "observed", "halo", 0, 60)
    db = tmp_path / "journal.sqlite"
    _populate(db, [_sample(cohort, now - timedelta(days=1), .6)])
    with ThreadPoolExecutor(2) as workers:
        snapshots = list(workers.map(lambda _: history.load_snapshots(db, [cohort], policy, now), range(2)))
    assert snapshots[0] == snapshots[1]
    assert snapshots[0][1] is None
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM threshold_snapshots").fetchone()[0] == 1


def test_scheduled_look_selection_uses_cadence_not_scores(tmp_path):
    from prediction.observation_schedule import scheduled_looks

    cohort = history.ThresholdCohort("r", "normal", "field-a", (30., -95.), "observed", "halo", 0, 60)
    start = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    db = tmp_path / "look-schedule.sqlite"
    _populate(db, [
        _sample(cohort, start, .99, scheduled=False),
        _sample(cohort, start + timedelta(minutes=5), 0),
        _sample(cohort, start + timedelta(minutes=15), 1),
        _sample(cohort, start + timedelta(hours=6, minutes=5), .5),
    ])
    looks = scheduled_looks(db, start, start + timedelta(hours=12), site="field-a")
    assert [look["run_id"] for look in looks] == ["1", "3"]
    assert all(look["look_reason"] == "scheduled" and "score" not in look for look in looks)

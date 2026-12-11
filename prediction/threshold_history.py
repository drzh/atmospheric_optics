"""Indexed decision history within the private prediction journal."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from prediction.journal_db import journal_transaction
from prediction.thresholds import GateEvidence, ThresholdPolicy, ThresholdSnapshot, evaluate_threshold, fingerprint

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ThresholdCohort:
    model_revision: str
    score_profile: str
    site_id: str
    location: tuple[float, float]
    weather_mode: str
    phenomenon: str
    lead_hours: float
    cadence_minutes: int

    @property
    def key(self) -> str:
        return fingerprint((SCHEMA_VERSION, asdict(self)))


def utc_text(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _time_bin(moment: datetime, minutes: int) -> datetime:
    seconds = minutes * 60
    return datetime.fromtimestamp(math.floor(moment.timestamp() / seconds) * seconds, tz=timezone.utc)


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS threshold_samples (
            schema_version INTEGER NOT NULL,
            cohort TEXT NOT NULL, cohort_data TEXT NOT NULL,
            issued_at TEXT NOT NULL, sample_bin TEXT NOT NULL,
            scheduled INTEGER NOT NULL, run_id TEXT NOT NULL,
            valid_at TEXT NOT NULL, record TEXT NOT NULL,
            PRIMARY KEY (schema_version, cohort, run_id)
        )
    """)
    connection.execute("""
        CREATE INDEX IF NOT EXISTS threshold_samples_cohort_bin
        ON threshold_samples(schema_version, cohort, sample_bin, scheduled DESC, issued_at, run_id)
    """)
    connection.execute("""
        CREATE INDEX IF NOT EXISTS threshold_samples_run
        ON threshold_samples(schema_version, run_id)
    """)
    connection.execute("""
        CREATE INDEX IF NOT EXISTS threshold_samples_valid
        ON threshold_samples(schema_version, valid_at)
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS threshold_snapshots (
            schema_version INTEGER NOT NULL, cohort TEXT NOT NULL, policy TEXT NOT NULL,
            as_of TEXT NOT NULL, snapshot TEXT NOT NULL,
            PRIMARY KEY (schema_version, cohort, policy, as_of)
        )
    """)


def _source_times(sources: list[dict], issued_at: datetime) -> list[dict]:
    metadata = []
    for source in sources:
        value = source.get("timestamp", "")
        model = source.get("kind") == "forecast_model"
        moment = None
        if value:
            try:
                moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                stamp = value.split(" f", 1)[0] if model else value
                format_string = "%Y%m%d %Hz" if model else {
                    14: "%Y%m%d %H%Mz", 16: "%Y%m%d %H%M%Sz",
                }.get(len(stamp))
                if format_string is not None:
                    try:
                        moment = datetime.strptime(stamp, format_string)
                    except ValueError:
                        pass
        if moment is not None and moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        metadata.append({
            **source, "timestamp_basis": "model_initialization" if model else "observation",
            "age_at_issue_seconds": (issued_at - moment).total_seconds() if moment is not None else None,
        })
    return metadata


def make_sample(
    cohort: ThresholdCohort, issued_at: datetime, valid_at: datetime, raw_score: float,
    result: dict, sources: list[dict], *, scheduled: bool,
) -> dict:
    return {
        "cohort": asdict(cohort),
        "issued_at": utc_text(issued_at),
        "sample_bin": utc_text(_time_bin(issued_at, cohort.cadence_minutes)),
        "valid_at": utc_text(valid_at),
        "scheduled": scheduled,
        "raw_score": raw_score,
        "final_score": result["score"],
        "gates": result["gates"],
        "source_timestamps": _source_times(sources, issued_at),
    }


def _sample_rows(run_id: str, samples: list[dict]):
    for sample in samples:
        cohort = ThresholdCohort(**sample["cohort"])
        yield (
            SCHEMA_VERSION, cohort.key, json.dumps(sample["cohort"], separators=(",", ":")),
            sample["issued_at"], sample["sample_bin"], int(sample["scheduled"]), run_id,
            sample["valid_at"], json.dumps({key: value for key, value in sample.items() if key != "cohort"}, separators=(",", ":")),
        )


def store_samples(connection: sqlite3.Connection, run_id: str, samples: list[dict]) -> int:
    return connection.executemany(
        "INSERT OR IGNORE INTO threshold_samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        _sample_rows(run_id, samples),
    ).rowcount


def _eligible(row: dict) -> bool:
    gates, score = row["gates"], row["final_score"]
    return (
        gates["geometry_eligible"] is True and gates["essential_input"] is True
        and gates["required_ingredient"] is not None and score is not None
        and math.isfinite(score) and 0 <= score <= 1
    )


def _rank(sorted_scores: list[float], quantile: float) -> float:
    return sorted_scores[max(0, math.ceil(len(sorted_scores) * quantile) - 1)]


def _snapshot_time(cohort: ThresholdCohort, policy: ThresholdPolicy, issued_at: datetime) -> datetime:
    refresh = _time_bin(issued_at, policy.history.refresh_hours * 60)
    return _time_bin(refresh, cohort.cadence_minutes)


def _history_rows(connection, cohort, start, before):
    return connection.execute("""
        SELECT sample_bin, record FROM threshold_samples
        WHERE schema_version = ? AND cohort = ? AND sample_bin >= ? AND sample_bin < ? AND issued_at < ?
        ORDER BY sample_bin, scheduled DESC, issued_at, run_id
    """, (SCHEMA_VERSION, cohort.key, utc_text(start), utc_text(before), utc_text(before)))


def _deduplicate(rows):
    previous = None
    for sample_bin, record in rows:
        if sample_bin != previous:
            yield json.loads(record)
            previous = sample_bin


def _build_snapshot(connection, cohort, policy, as_of):
    start = as_of - timedelta(days=policy.history.window_days)
    rows = list(_deduplicate(_history_rows(connection, cohort, start, as_of)))
    eligible = [row for row in rows if _eligible(row)]
    scores = sorted(row["final_score"] for row in eligible)
    days = {row["sample_bin"][:10] for row in eligible}
    count = len(scores)
    span = (
        (datetime.fromisoformat(eligible[-1]["sample_bin"]) - datetime.fromisoformat(eligible[0]["sample_bin"])).total_seconds() / 86400
        if eligible else 0.0
    )
    positives = sum(score > 0 for score in scores)
    options = policy.resolve(cohort.phenomenon, cohort.site_id, cohort.weather_mode, cohort.lead_hours)
    history = policy.history
    reason = next((reason for passes, reason in (
        (count >= history.min_samples, "insufficient_samples"),
        (span >= history.min_span_days, "insufficient_span"),
        (len(days) >= history.min_distinct_eligible_days, "insufficient_eligible_days"),
        (positives >= history.min_positive_samples, "insufficient_positive_samples"),
        (count * (1 - options.alert_quantile) + 1e-9 >= history.min_expected_tail_samples, "insufficient_tail_samples"),
        (bool(scores) and scores[0] != scores[-1], "constant_distribution"),
    ) if not passes), None)
    watch = _rank(scores, options.watch_quantile) if count else None
    alert = _rank(scores, options.alert_quantile) if count else None
    if reason is None and (not watch or not alert):
        reason = "zero_quantile"
    return ThresholdSnapshot(
        fingerprint((cohort.key, policy.fingerprint, utc_text(as_of))), utc_text(as_of), cohort.key, history.window_days,
        history_samples=count, distinct_eligible_days=len(days), positive_samples=positives, span_days=span,
        watch_value=watch, alert_value=alert, watch_ties=scores.count(watch), alert_ties=scores.count(alert),
        fallback_reason=reason, eligible_fraction=count / len(rows) if rows else None,
        gap_days=max(0, (as_of.date() - start.date()).days - len(days)),
    )


def load_snapshots(
    path: str | Path | None, cohorts: list[ThresholdCohort], policy: ThresholdPolicy, issued: datetime, *, persist: bool = True,
):
    if not path:
        return {}, "journal_disabled"
    if not Path(path).is_file():
        return {}, "insufficient_history"
    try:
        transaction = journal_transaction(path) if persist else closing(_open_readonly(path))
        with transaction as connection:
            if persist:
                _ensure_schema(connection)
            elif not connection.execute("SELECT 1 FROM sqlite_master WHERE name='threshold_samples'").fetchone():
                return {}, "insufficient_history"
            snapshots = {}
            for cohort in cohorts:
                as_of = _snapshot_time(cohort, policy, issued)
                if issued - as_of > timedelta(hours=policy.history.snapshot_ttl_hours):
                    snapshots[cohort.key] = ThresholdSnapshot(
                        fingerprint((cohort.key, policy.fingerprint, utc_text(as_of))), utc_text(as_of), cohort.key,
                        policy.history.window_days, fallback_reason="stale_snapshot",
                    )
                    continue
                key = (SCHEMA_VERSION, cohort.key, policy.fingerprint, utc_text(as_of))
                lookup = "SELECT snapshot FROM threshold_snapshots WHERE schema_version = ? AND cohort = ? AND policy = ? AND as_of = ?"
                existing = connection.execute(lookup, key).fetchone()
                if existing is None:
                    snapshot = _build_snapshot(connection, cohort, policy, as_of)
                    if persist:
                        connection.execute("INSERT OR IGNORE INTO threshold_snapshots VALUES (?, ?, ?, ?, ?)", (*key, json.dumps(asdict(snapshot))))
                        existing = connection.execute(lookup, key).fetchone()
                    else:
                        existing = (json.dumps(asdict(snapshot)),)
                snapshots[cohort.key] = ThresholdSnapshot(**json.loads(existing[0]))
            return snapshots, None
    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
        LOGGER.warning("Threshold history unavailable: %s", exc)
        return {}, "history_unavailable"


def backfill(path, *, dry_run: bool) -> dict:
    from prediction.verification import _connect, _decode_payload

    def archived_runs(connection):
        for run_id, payload in connection.execute("SELECT id, payload FROM runs"):
            yield run_id, _decode_payload(payload).get("threshold_samples", [])

    def migrate(connection):
        available = processed = unknown = 0
        for run_id, samples in archived_runs(connection):
            if not samples:
                unknown += 1
                continue
            available += len(samples)
            if not dry_run:
                processed += store_samples(connection, run_id, samples)
        return {"dry_run": dry_run, "available_samples": available, "inserted_samples": processed, "legacy_unknown_runs": unknown}

    if dry_run:
        with closing(_open_readonly(path)) as connection:
            return migrate(connection)
    with _connect(path) as connection:
        _ensure_schema(connection)
        return migrate(connection)


def _open_readonly(path):
    return sqlite3.connect(Path(path).expanduser().resolve().as_uri() + "?mode=ro", uri=True)


def prune_samples(path, policy: ThresholdPolicy, now: datetime) -> dict:
    from prediction.verification import _connect

    cutoff = utc_text(now - timedelta(days=policy.history.retention_days))
    with _connect(path) as connection:
        _ensure_schema(connection)
        samples = connection.execute("DELETE FROM threshold_samples WHERE schema_version = ? AND sample_bin < ?", (SCHEMA_VERSION, cutoff)).rowcount
        snapshots = connection.execute("DELETE FROM threshold_snapshots WHERE schema_version = ? AND as_of < ?", (SCHEMA_VERSION, cutoff)).rowcount
    return {"cutoff": cutoff, "samples_removed": samples, "snapshots_removed": snapshots}


def threshold_report(path, policy: ThresholdPolicy, as_of: datetime, method: str, *, replay: bool = False, start_at=None) -> list[dict]:
    """Describe candidate workload without estimating forecast skill."""
    from prediction.calibration import calibration_cases, skill_checked_cutoff

    result = []
    cases_by_as_of = {}
    with closing(_open_readonly(path)) as connection:
        table_exists = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='threshold_samples'").fetchone()
        if not table_exists:
            return result
        start = start_at or as_of - timedelta(days=policy.history.window_days)
        if start >= as_of:
            raise ValueError("Replay start must be earlier than its as-of time.")
        cohorts = connection.execute("""
            SELECT DISTINCT cohort_data FROM threshold_samples WHERE schema_version = ? AND issued_at < ? AND sample_bin >= ?
        """, (SCHEMA_VERSION, utc_text(as_of), utc_text(start)))
        for (raw,) in cohorts:
            cohort = ThresholdCohort(**json.loads(raw))
            if cohort.model_revision != policy.model_revision:
                continue
            rows = list(_deduplicate(_history_rows(connection, cohort, start, as_of)))
            eligible = [row for row in rows if _eligible(row)]
            scores = sorted(row["final_score"] for row in eligible)
            options = policy.resolve(cohort.phenomenon, cohort.site_id, cohort.weather_mode, cohort.lead_hours)
            snapshot = _build_snapshot(connection, cohort, policy, _snapshot_time(cohort, policy, as_of))
            references = {}
            workloads = {}
            for style in dict.fromkeys(("legacy_0.8", "fixed", method)):
                watch_candidates = alert_candidates = qualified = episodes = 0
                last_episode = None
                cutoff_changes = []
                checks = {}
                for row in rows:
                    issued = datetime.fromisoformat(row["issued_at"])
                    score = row["final_score"]
                    gate = GateEvidence(**row["gates"])
                    reference = None
                    skill = None
                    if style in {"hybrid", "adaptive"}:
                        anchor = _snapshot_time(cohort, policy, issued if replay else as_of)
                        if anchor not in checks:
                            if anchor not in cases_by_as_of:
                                cases_by_as_of[anchor] = calibration_cases(connection, policy, anchor)
                            checks[anchor] = skill_checked_cutoff(cases_by_as_of[anchor], cohort, policy, style)
                        skill = checks[anchor]
                        if replay:
                            if anchor not in references:
                                references[anchor] = _build_snapshot(connection, cohort, policy, anchor)
                            reference = references[anchor]
                        else:
                            reference = snapshot
                    decision = evaluate_threshold(
                        score if score is not None else math.nan, gate, options,
                        "fixed" if style == "legacy_0.8" else style, reference, skill=skill,
                    )
                    watch = alert = 0.8
                    if style != "legacy_0.8":
                        watch, alert = decision["watch_threshold"], decision["alert_threshold"]
                    if not cutoff_changes or cutoff_changes[-1]["alert"] != alert or cutoff_changes[-1]["watch"] != watch:
                        cutoff_changes.append({"as_of": row["issued_at"], "watch": watch, "alert": alert})
                    if score is None or score <= 0 or alert is None:
                        continue
                    watch_candidates += score >= watch
                    alert_candidates += score >= alert
                    gate_ok = decision["gates_allow_notification"] if style == "legacy_0.8" else decision["level"] == "alert"
                    if score >= alert and gate_ok:
                        qualified += 1
                        if last_episode is None or issued - last_episode >= timedelta(hours=1):
                            episodes += 1
                        last_episode = issued
                workloads[style] = {
                    "watch_candidates": watch_candidates, "alert_candidates": alert_candidates,
                    "gate_qualified": qualified, "episodes": episodes,
                    "alert_candidate_fraction": alert_candidates / len(rows) if rows else None,
                    "gate_qualified_fraction": qualified / len(rows) if rows else None,
                    "alerts_per_day": qualified / max(1, (as_of - start).total_seconds() / 86400),
                    "cutoff_changes": cutoff_changes,
                }
            result.append({
                "cohort": json.loads(raw), "samples": len(rows), "eligible": len(eligible),
                "invalid_or_ineligible": len(rows) - len(eligible), "zero_scores": scores.count(0),
                "invalid_scores": sum(row["final_score"] is None for row in rows),
                "geometry_blocked": sum(row["gates"]["geometry_eligible"] is False for row in rows),
                "unknown_geometry": sum(row["gates"]["geometry_eligible"] is None for row in rows),
                "missing_critical_inputs": sum(row["gates"]["essential_input"] is not True for row in rows),
                "eligible_days": len({row["sample_bin"][:10] for row in eligible}),
                "reference": asdict(snapshot), "workload": workloads,
                "quantiles": {f"P{q}": _rank(scores, q / 100) if scores else None for q in (50, 90, 95, 97, 98, 99)},
            })
    return result

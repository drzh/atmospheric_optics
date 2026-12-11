"""Chronological, non-alert calibration with explicitly compatible score cohorts."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math

from prediction.threshold_history import SCHEMA_VERSION, ThresholdCohort, _eligible, _open_readonly, utc_text
from prediction.thresholds import GateEvidence, ThresholdPolicy


@dataclass(frozen=True)
class CalibrationCase:
    cohort: ThresholdCohort
    issue: datetime
    valid: datetime
    score: float
    outcome: int
    gates: GateEvidence
    run_id: str = ""
    scheduled: bool = False


@dataclass(frozen=True)
class CalibrationAssessment:
    status: str
    level: str | None = None
    held_out_from: datetime | None = None
    training: tuple[CalibrationCase, ...] = ()
    holdout: tuple[CalibrationCase, ...] = ()
    mapping: tuple[tuple[float, float], ...] = ()
    brier: float | None = None
    brier_climatology: float | None = None
    brier_skill: float | None = None

    def summary(self) -> dict:
        return {
            "status": self.status,
            "pooling_level": self.level,
            "held_out_from": self.held_out_from.isoformat() if self.held_out_from else None,
            "training": _counts(self.training),
            "holdout": _counts(self.holdout),
            "calibration": self.mapping,
            "brier": self.brier,
            "brier_climatology": self.brier_climatology,
            "brier_skill": self.brier_skill,
        }


def _counts(cases):
    seen = sum(case.outcome for case in cases)
    return {"looks": len(cases), "seen": seen, "looked_not_seen": len(cases) - seen}


def calibration_cases(connection, policy: ThresholdPolicy, as_of: datetime) -> list[CalibrationCase]:
    """Join indexed predictions to physical looks at the same site and valid UTC minute."""
    tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"outcomes", "threshold_samples"} <= tables:
        return []
    if not {"look_reason", "labeled_at"} <= {row[1] for row in connection.execute("PRAGMA table_info(outcomes)")}:
        return []

    from prediction.verification import LABEL_VALUES, NON_ALERT_LOOKS

    start = utc_text(as_of - timedelta(days=policy.calibration.window_days))
    end = utc_text(as_of)
    revisions = {policy.model_revision, *policy.calibration.score_compatible_revisions}
    cases = {}
    rows = connection.execute("""
        SELECT sample.run_id, sample.cohort_data, sample.issued_at, sample.valid_at, sample.record,
               labels.outcome
        FROM outcomes AS labels
        JOIN threshold_samples AS looked ON looked.schema_version = ? AND looked.run_id = labels.run_id
            AND json_extract(looked.cohort_data, '$.phenomenon') = labels.phenomenon
            AND json_extract(looked.cohort_data, '$.lead_hours') = 0
        JOIN threshold_samples AS sample ON sample.schema_version = looked.schema_version
            AND sample.valid_at >= substr(looked.valid_at, 1, 16) || ':00'
            AND sample.valid_at < strftime('%Y-%m-%dT%H:%M:00', looked.valid_at, '+1 minute')
            AND json_extract(sample.cohort_data, '$.location') = json_extract(looked.cohort_data, '$.location')
            AND json_extract(sample.cohort_data, '$.site_id') = json_extract(looked.cohort_data, '$.site_id')
            AND json_extract(sample.cohort_data, '$.phenomenon') = labels.phenomenon
        WHERE labels.look_reason IN (?, ?, ?) AND labels.outcome IN ('seen', 'looked_not_seen')
            AND labels.labeled_at >= looked.valid_at AND labels.labeled_at < ?
            AND looked.valid_at >= ? AND looked.valid_at < ?
            AND sample.issued_at <= sample.valid_at AND sample.valid_at < ?
        ORDER BY CASE labels.look_reason WHEN 'camera' THEN 0 WHEN 'scheduled' THEN 1 ELSE 2 END,
                 labels.labeled_at, labels.run_id
    """, (SCHEMA_VERSION, *sorted(NON_ALERT_LOOKS), end, start, end, end))
    for run_id, raw_cohort, issue, valid, raw_record, outcome in rows:
        cohort = ThresholdCohort(**json.loads(raw_cohort))
        record = json.loads(raw_record)
        if cohort.model_revision not in revisions or not _eligible(record):
            continue
        cases.setdefault((run_id, cohort.key), CalibrationCase(
            cohort, datetime.fromisoformat(issue), datetime.fromisoformat(valid),
            record["final_score"], LABEL_VALUES[outcome], GateEvidence(**record["gates"]),
            run_id=run_id, scheduled=record["scheduled"],
        ))
    return list(cases.values())


def _lead_bucket(hours):
    if hours <= 6:
        return "0–6h"
    if hours <= 24:
        return ">6–24h"
    return ">24h"


def _site(cohort):
    return cohort.site_id, tuple(cohort.location)


def _physical_looks(cases, desired_lead, revision):
    """Take one prediction per site and valid minute within each pool."""
    selected = {}
    for case in sorted(cases, key=lambda case: (
        case.cohort.model_revision != revision, abs(case.cohort.lead_hours - desired_lead),
        not case.scheduled, case.issue, case.run_id,
    )):
        moment = case.valid.replace(second=0, microsecond=0)
        selected.setdefault((_site(case.cohort), moment), case)
    return tuple(selected.values())


def _choose_split(cases):
    dates = sorted({case.valid.date() for case in cases})
    if len(dates) < 2:
        return None
    test_days = min(len(dates) - 1, math.ceil(.30 * len(dates)))
    return datetime.combine(dates[-test_days], datetime.min.time(), tzinfo=timezone.utc)


def assess_calibration(cases, cohort, policy, *, held_out_from=None):
    """Choose the finest pool meeting counts, then evaluate its independent holdout."""
    from prediction.verification import _brier_against_climatology, _fit_isotonic

    revisions = {policy.model_revision, *policy.calibration.score_compatible_revisions}
    broad = [
        case for case in cases
        if case.cohort.phenomenon == cohort.phenomenon
        and case.cohort.weather_mode == cohort.weather_mode
        and case.cohort.score_profile == cohort.score_profile
        and case.cohort.model_revision in revisions
    ]
    split = held_out_from or _choose_split(broad)
    if split is None:
        return CalibrationAssessment("insufficient_chronological_labels", training=tuple(broad))
    same_bucket = [case for case in broad if _lead_bucket(case.cohort.lead_hours) == _lead_bucket(cohort.lead_hours)]
    site_bucket = [case for case in same_bucket if _site(case.cohort) == _site(cohort)]
    settings = policy.calibration

    training = holdout = ()
    for level, pool in (("site_and_lead_bucket", site_bucket), ("lead_bucket", same_bucket), ("phenomenon_and_mode", broad)):
        training = _physical_looks([case for case in pool if case.valid < split and case.issue < split], cohort.lead_hours, policy.model_revision)
        holdout = _physical_looks([case for case in pool if case.valid >= split and case.issue >= split], cohort.lead_hours, policy.model_revision)
        training_counts = _counts(training)
        holdout_counts = _counts(holdout)
        if (
            training_counts["seen"] >= settings.min_train_positive
            and training_counts["looked_not_seen"] >= settings.min_train_negative
            and holdout_counts["seen"] >= settings.min_holdout_positive
            and holdout_counts["looked_not_seen"] >= settings.min_holdout_negative
        ):
            break
    else:
        return CalibrationAssessment("insufficient_class_counts", held_out_from=split, training=training, holdout=holdout)

    pairs = [(case.score, case.outcome) for case in training]
    mapping = tuple(_fit_isotonic(pairs))
    predicted = [(next((rate for upper, rate in mapping if case.score <= upper), mapping[-1][1]), case.outcome) for case in holdout]
    brier = sum((probability - outcome)**2 for probability, outcome in predicted) / len(predicted)
    reference, skill = _brier_against_climatology(pairs, predicted)
    return CalibrationAssessment("evaluated", level, split, training, holdout, mapping, brier, reference, skill)


def calibration_targets(connection, policy, as_of):
    """Yield the scored cohorts present in the recent workload index."""
    if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='threshold_samples'").fetchone():
        return []
    rows = connection.execute("""
        SELECT min(cohort_data) FROM threshold_samples
        WHERE schema_version = ? AND valid_at >= ? AND issued_at < ?
        GROUP BY cohort ORDER BY cohort
    """, (SCHEMA_VERSION, utc_text(as_of - timedelta(days=policy.calibration.window_days)), utc_text(as_of)))
    return [
        cohort for (raw,) in rows
        if (cohort := ThresholdCohort(**json.loads(raw))).model_revision == policy.model_revision
    ]


def calibration_report(path, policy, as_of, *, held_out_from=None):
    from prediction.pipeline import SUPPORTED_PHENOMENA

    if held_out_from is not None and held_out_from >= as_of:
        raise ValueError("Holdout start must be earlier than the as-of time.")
    with closing(_open_readonly(path)) as connection:
        targets = calibration_targets(connection, policy, as_of)
        cases = calibration_cases(connection, policy, as_of)
    report = [{
        "phenomenon": cohort.phenomenon, "mode": cohort.weather_mode, "site": cohort.site_id,
        "location": cohort.location, "lead_hours": cohort.lead_hours, "score_profile": cohort.score_profile,
        **assess_calibration(cases, cohort, policy, held_out_from=held_out_from).summary(),
    } for cohort in targets]
    represented = {cohort.phenomenon for cohort in targets}
    report.extend({
        "phenomenon": phenomenon,
        **CalibrationAssessment("insufficient_indexed_data").summary(),
    } for phenomenon in SUPPORTED_PHENOMENA if phenomenon not in represented)
    return report


def _gate_qualified(case, options):
    from prediction.thresholds import evaluate_threshold

    return evaluate_threshold(case.score, case.gates, options, "fixed")["gates_allow_notification"]


def _training_cutoff(cases, options, floor):
    positives = sum(case.outcome for case in cases)
    by_score = {}
    for case in cases:
        if case.score >= floor and _gate_qualified(case, options):
            outcomes = by_score.setdefault(case.score, [0, 0])
            outcomes[case.outcome] += 1
    best_cutoff = None
    best_f1 = 0.0
    tp = fp = 0
    for score in sorted(by_score, reverse=True):
        negative, positive = by_score[score]
        tp += positive
        fp += negative
        f1 = 2 * tp / (tp + fp + positives)
        if f1 > best_f1:
            best_cutoff, best_f1 = score, f1
    return best_cutoff, best_f1


def _operating_metrics(cases, options, cutoff):
    tp = fp = positives = 0
    observed_days = set()
    for case in cases:
        positives += case.outcome
        observed_days.add(case.valid.date())
        if case.score >= cutoff and _gate_qualified(case, options):
            tp += case.outcome
            fp += 1 - case.outcome
    return {
        "tp": tp, "fp": fp, "fn": positives - tp, "tn": len(cases) - positives - fp,
        "looks": len(cases), "seen": positives, "alerts": tp + fp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives if positives else None,
        "observed_days": len(observed_days),
        "alerts_per_day": (tp + fp) / len(observed_days) if observed_days else None,
    }


def skill_checked_cutoff(cases, cohort, policy, method, *, held_out_from=None):
    """Train a gated F1 cutoff and authorize it only with positive Brier skill."""
    fit = assess_calibration(cases, cohort, policy, held_out_from=held_out_from)
    validation = fit.summary()
    validation.pop("calibration")
    if fit.status != "evaluated":
        return validation
    options = policy.resolve(cohort.phenomenon, cohort.site_id, cohort.weather_mode, cohort.lead_hours)
    floor = options.alert_floor if method == "hybrid" else 0.0
    cutoff, f1 = _training_cutoff(fit.training, options, floor)
    validation.update(
        training_rule="f1", training_f1=f1,
        fixed_holdout=_operating_metrics(fit.holdout, options, options.fixed_alert),
    )
    if cutoff is not None:
        validation["candidate_threshold"] = cutoff
        validation["candidate_holdout"] = _operating_metrics(fit.holdout, options, cutoff)
    if fit.brier_skill is None or fit.brier_skill <= 0:
        validation["status"] = "no_positive_holdout_skill"
    elif cutoff is None:
        validation["status"] = "no_training_alert_candidates"
    else:
        validation.update(status="passed", threshold=cutoff)
    return validation


def skill_for_request(path, cohorts, policy, issued, method):
    """Only learn from labels that were available before this refresh window."""
    from collections import Counter
    import logging
    import sqlite3
    from prediction.threshold_history import _time_bin

    if not path:
        return {}
    as_of = _time_bin(issued, policy.history.refresh_hours * 60)
    try:
        with closing(_open_readonly(path)) as connection:
            cases = calibration_cases(connection, policy, as_of)
    except (OSError, sqlite3.Error, ValueError) as exc:
        logging.getLogger(__name__).info("Calibration unavailable: %s", exc)
        return {cohort.key: {"status": "calibration_unavailable"} for cohort in cohorts}
    evidence = {
        cohort.key: skill_checked_cutoff(cases, cohort, policy, method) for cohort in cohorts
    }
    logging.getLogger(__name__).info("Optics threshold skill checks: %s", dict(Counter(
        item["status"] for item in evidence.values()
    )))
    return evidence


def export_learned_cutoffs(path, policy, as_of, method, *, held_out_from=None):
    """Export only checked cutoffs, with their exact cohort and holdout evidence."""
    if method not in {"hybrid", "adaptive"}:
        raise ValueError("Learned cutoffs require hybrid or adaptive mode.")
    if held_out_from is not None and held_out_from >= as_of:
        raise ValueError("Holdout start must be earlier than the as-of time.")
    with closing(_open_readonly(path)) as connection:
        cases = calibration_cases(connection, policy, as_of)
        targets = calibration_targets(connection, policy, as_of)
    cutoffs = []
    for cohort in targets:
        evidence = skill_checked_cutoff(cases, cohort, policy, method, held_out_from=held_out_from)
        if evidence["status"] == "passed":
            cutoffs.append({
                "cohort": {
                    "phenomenon": cohort.phenomenon, "mode": cohort.weather_mode, "site": cohort.site_id,
                    "location": cohort.location, "lead_hours": cohort.lead_hours, "score_profile": cohort.score_profile,
                    "model_revision": cohort.model_revision,
                },
                **evidence,
            })
    return cutoffs

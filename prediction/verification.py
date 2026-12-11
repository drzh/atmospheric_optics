"""Journal, replay, and evaluate atmospheric optics predictions offline."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sqlite3
import subprocess
import uuid
import zlib
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from interfaces.parameters import parse_at_time
from prediction.journal_db import journal_transaction

LOGGER = logging.getLogger(__name__)
MODEL_REVISION = "physics-2026-12-10-r2"
OUTCOMES = ("seen", "looked_not_seen", "did_not_look")
LOOK_REASONS = ("alert", "scheduled", "incidental", "camera")
NON_ALERT_LOOKS = frozenset({"scheduled", "incidental", "camera"})
LABEL_VALUES = {"seen": 1, "looked_not_seen": 0}
LUNAR_PHENOMENA = {"lunar_halo", "lunar_pillar", "paraselenae", "lunar_corona", "moonbow"}
THIN_CLOUD_PHENOMENA = {"halo", "parhelia", "lunar_halo", "paraselenae"}


def journal_enabled() -> bool:
    return bool(os.getenv("ATMOSPHERIC_OPTICS_JOURNAL"))


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    return value


def _decode_payload(payload: str | bytes) -> dict:
    # Existing journals store JSON text. New runs store compressed JSON as a SQLite BLOB.
    if isinstance(payload, bytes):
        try:
            payload = zlib.decompress(payload)
        except zlib.error as exc:
            raise ValueError("The verification journal contains an unreadable run payload.") from exc
    return json.loads(payload)


@contextmanager
def _connect(path):
    with journal_transaction(path) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS outcomes "
            "(run_id TEXT, phenomenon TEXT, outcome TEXT, look_reason TEXT NOT NULL DEFAULT 'unknown', "
            "labeled_at TEXT, PRIMARY KEY(run_id, phenomenon))"
        )
        required = {"look_reason", "labeled_at"}
        columns = {row[1] for row in connection.execute("PRAGMA table_info(outcomes)")}
        if not required <= columns:
            connection.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in connection.execute("PRAGMA table_info(outcomes)")}
            if "look_reason" not in columns:
                connection.execute("ALTER TABLE outcomes ADD COLUMN look_reason TEXT NOT NULL DEFAULT 'unknown'")
            if "labeled_at" not in columns:
                connection.execute("ALTER TABLE outcomes ADD COLUMN labeled_at TEXT")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS outcome_sources "
            "(run_id TEXT, phenomenon TEXT, source TEXT, PRIMARY KEY(run_id, phenomenon))"
        )
        yield connection


def record_run(result, points, slots, snapshots, location, spatial_resolution_km, threshold_samples=()):
    """Save observed inputs before advection, plus the features and scores used."""
    path = os.getenv("ATMOSPHERIC_OPTICS_JOURNAL")
    if not path:
        return
    run_id = uuid.uuid4().hex
    try:
        try:
            version = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                stderr=subprocess.DEVNULL, text=True, timeout=2,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            version = "unknown"
        payload = {
            "model_revision": MODEL_REVISION,
            "git_commit": version,
            "result": result,
            "location": location,
            "spatial_resolution_km": spatial_resolution_km,
            "slots": slots,
            "threshold_samples": threshold_samples,
            "points": [
                {
                    "key": key, "features": point.features,
                    "sources": [asdict(source) for source in point.sources],
                    "scores": point.probabilities,
                    "components": {name: asdict(value) for name, value in point.debug_components.items()},
                }
                for key, point in points.items()
            ],
            "snapshots": [
                {"key": key, "weather": value.weather, "sources": [asdict(source) for source in value.sources]}
                for key, value in snapshots.items()
            ],
        }
        encoded = json.dumps(_clean(payload), allow_nan=False, separators=(",", ":")).encode("utf-8")
        with _connect(path) as connection:
            connection.execute("INSERT INTO runs VALUES (?, ?)", (run_id, zlib.compress(encoded)))
            if threshold_samples:
                from prediction.threshold_history import _ensure_schema, store_samples

                _ensure_schema(connection)
                store_samples(connection, run_id, _clean(threshold_samples))
        result["run_id"] = run_id
    except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
        LOGGER.warning("Unable to journal prediction: %s", exc)


def _label(connection, run_id, phenomenon, outcome, source, look_reason):
    if outcome not in OUTCOMES:
        raise ValueError(f"Invalid outcome {outcome!r}")
    if look_reason not in LOOK_REASONS:
        raise ValueError(f"Look reason must be one of {', '.join(LOOK_REASONS)}.")
    row = connection.execute("SELECT payload FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None or phenomenon not in {item["id"] for item in _decode_payload(row[0])["result"]["phenomena"]}:
        raise ValueError(f"Unknown run or phenomenon {run_id}/{phenomenon}")
    connection.execute(
        "INSERT OR REPLACE INTO outcomes (run_id, phenomenon, outcome, look_reason, labeled_at) VALUES (?, ?, ?, ?, ?)",
        (run_id, phenomenon, outcome, look_reason, datetime.now(timezone.utc).isoformat(timespec="microseconds")),
    )
    connection.execute("INSERT OR REPLACE INTO outcome_sources VALUES (?, ?, ?)", (run_id, phenomenon, source))


def label(path, run_id, phenomenon, outcome, source="manual", *, look_reason):
    with _connect(path) as connection:
        _label(connection, run_id, phenomenon, outcome, source, look_reason)


def import_labels(path, csv_path):
    """Import human-reviewed camera or visual observations for the current slot."""
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as data, _connect(path) as connection:
        rows = csv.DictReader(data)
        fields = ("run_id", "phenomenon", "outcome", "source", "look_reason")
        if not set(fields).issubset(rows.fieldnames or ()):
            raise ValueError("The labels CSV requires run_id, phenomenon, outcome, source, and look_reason columns.")
        count = 0
        for row in rows:
            values = [(row[name] or "").strip() for name in fields]
            if not all(values):
                raise ValueError(f"Missing label fields on CSV line {rows.line_num}.")
            _label(connection, *values)
            count += 1
    return count


def replay(path, run_id, threshold_mode=None):
    """Re-run a journaled request with the saved weather and the current model."""
    from prediction.pipeline import predict_all
    from weather_sources.snapshots import SourceAttribution, WeatherSnapshot

    with _connect(path) as connection:
        row = connection.execute("SELECT payload FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown run {run_id!r}.")
    payload = _decode_payload(row[0])
    if not payload.get("snapshots"):
        raise ValueError("This run predates archived weather snapshots and cannot be replayed.")
    snapshots = {
        tuple(item["key"]): WeatherSnapshot(
            item["weather"], tuple(SourceAttribution(**source) for source in item["sources"]),
        )
        for item in payload["snapshots"]
    }

    def archived_weather(lat, lon, mode, at_time, **_):
        key = (round(lat, 4), round(lon, 4), mode, at_time.isoformat())
        if key not in snapshots:
            raise ValueError(f"Archived weather is missing for {key}.")
        return snapshots[key]

    previous = payload["result"]
    request = previous["request"]
    options = request["options"]
    lat, lon = payload.get("location", (request["location"]["lat"], request["location"]["lon"]))
    samples = payload.get("threshold_samples", [])
    result = predict_all(
        lat, lon, at_time=parse_at_time(request["prediction_time"]), mode=request["mode"],
        time_window_hours=request["time_window_hours"], phenomena=options.get("phenomena"),
        illumination=options["illumination"],
        spatial_resolution_km=payload.get("spatial_resolution_km", options.get("spatial_resolution_km")),
        lightweight=options.get("lightweight", False), debug=options.get("debug", False),
        threshold_mode=threshold_mode,
        threshold_site=samples[0]["cohort"]["site_id"] if samples else None,
        _snapshot_provider=archived_weather,
        _threshold_journal=path if threshold_mode is not None else None,
        _threshold_issued_at=parse_at_time(previous["generated_at"]) if threshold_mode is not None else None,
        _threshold_score_profile=samples[0]["cohort"]["score_profile"] if samples else None,
    )
    old_scores = {item["id"]: item["current"]["probability"] for item in previous["phenomena"]}
    return {
        "run_id": run_id, "previous_model_revision": payload["model_revision"], "prediction": result,
        "current_score_deltas": {
            item["id"]: round(item["current"]["probability"] - old_scores[item["id"]], 6)
            for item in result["phenomena"] if item["id"] in old_scores
        },
    }


@dataclass(frozen=True)
class Sample:
    time: datetime
    score: float | None
    outcome: int | None
    baseline: float | None
    peak_score: float | None
    look_reason: str = "unknown"


def _slot_features(payload, moment, phenomenon):
    for slot in payload.get("slots", ()):
        if parse_at_time(slot["time"]) == moment and phenomenon in slot["phenomena"]:
            return slot["phenomena"][phenomenon]["features"]
    return {}


def _eligible(phenomenon, sun, moon):
    # Keep twilight that can illuminate pillars or crepuscular rays.
    if phenomenon in LUNAR_PHENOMENA:
        return (sun is None or sun < -6) and (moon is None or moon >= -2)
    cutoff = -6 if phenomenon in {"sun_pillar", "crepuscular_rays", "anticrepuscular_rays"} else 0
    return sun is None or sun >= cutoff


def _thin_cloud_baseline(phenomenon, features):
    if phenomenon not in THIN_CLOUD_PHENOMENA:
        return None
    cover = features.get("cirrus_coverage")
    depth = features.get("cloud_optical_depth")
    thickness = features.get("cloud_optical_thickness")
    if cover is None or (depth is None and thickness is None):
        return None
    thin = 0 < depth <= 2 if depth is not None else 0 < thickness <= 0.25
    return float(cover >= 0.15 and thin)


def _samples(path):
    groups = defaultdict(list)
    with _connect(path) as connection:
        labels = {
            (run, phenomenon): (outcome, reason)
            for run, phenomenon, outcome, reason in connection.execute(
                "SELECT run_id, phenomenon, outcome, look_reason FROM outcomes",
            )
        }
        for run_id, raw in connection.execute("SELECT * FROM runs"):
            payload = _decode_payload(raw)
            result = payload["result"]
            request = result["request"]
            location = request.get("location", {})
            stamp = parse_at_time(request.get("prediction_time") or result.get("generated_at"))
            if stamp is None:
                continue
            celestial = result.get("celestial", {})
            sun = celestial.get("sun", {}).get("altitude")
            moon = celestial.get("moon", {}).get("altitude")
            for item in result["phenomena"]:
                phenomenon = item["id"]
                peak = item.get("peak", {})
                peak_time = parse_at_time(peak.get("time"))
                peak_features = _slot_features(payload, peak_time, phenomenon)
                peak_eligible = (
                    _eligible(phenomenon, peak_features.get("solar_elevation"), peak_features.get("moon_elevation"))
                    if peak_features else peak_time == stamp and _eligible(phenomenon, sun, moon)
                )
                peak_score = peak.get("probability") if peak_eligible else None
                eligible = _eligible(phenomenon, sun, moon)
                if not eligible and peak_score is None:
                    continue
                group = (payload["model_revision"], location.get("lat"), location.get("lon"), request.get("mode"), phenomenon)
                features = _slot_features(payload, stamp, phenomenon)
                outcome, look_reason = labels.get((run_id, phenomenon), (None, "unknown"))
                groups[group].append(Sample(
                    stamp, item["current"]["probability"] if eligible else None,
                    LABEL_VALUES.get(outcome),
                    _thin_cloud_baseline(phenomenon, features), peak_score, look_reason,
                ))
    return groups


def _percentile(scores, percentile):
    if not 0 <= percentile <= 1:
        raise ValueError("Percentile must be in [0, 1].")
    ordered = sorted(scores)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)] if ordered else None


def _metrics(pairs, threshold=None):
    positives = sum(outcome for _, outcome in pairs)
    negatives = len(pairs) - positives
    bins = defaultdict(list)
    by_score = defaultdict(list)
    for score, outcome in pairs:
        bins[min(9, int(score * 10))].append((score, outcome))
        by_score[score].append(outcome)

    tp = fp = auc = ap = 0
    for score in sorted(by_score, reverse=True):
        outcomes = by_score[score]
        added_tp = sum(outcomes)
        added_fp = len(outcomes) - added_tp
        if positives and negatives:
            auc += added_fp * (2 * tp + added_tp) / (2 * positives * negatives)
        tp += added_tp
        fp += added_fp
        if positives:
            ap += added_tp / positives * tp / (tp + fp)
    return {
        "brier": mean((score - outcome)**2 for score, outcome in pairs) if pairs else None,
        "roc_auc": auc if positives and negatives else None,
        "average_precision": ap if positives else None,
        "hit_rate": (
            sum(score >= threshold and outcome == 1 for score, outcome in pairs) / positives
            if positives and threshold is not None else None
        ),
        "false_alarm_rate": (
            sum(score >= threshold and outcome == 0 for score, outcome in pairs) / negatives
            if negatives and threshold is not None else None
        ),
        "reliability": [
            {"count": len(items), "mean_score": mean(s for s, _ in items), "observed_frequency": mean(y for _, y in items)}
            for _, items in sorted(bins.items())
        ],
    }


def _fit_isotonic(pairs):
    """Pool adjacent empirical rates until the fitted mapping is monotone."""
    if len({y for _, y in pairs}) < 2:
        return []
    tied = defaultdict(list)
    for score, outcome in pairs:
        tied[score].append(outcome)
    blocks = []
    for score, outcomes in sorted(tied.items()):
        blocks.append((score, sum(outcomes), len(outcomes)))
        while len(blocks) >= 2 and blocks[-2][1] / blocks[-2][2] > blocks[-1][1] / blocks[-1][2]:
            upper, positives, count = blocks.pop()
            _, prior_positives, prior_count = blocks.pop()
            blocks.append((upper, positives + prior_positives, count + prior_count))
    return [(upper, positives / count) for upper, positives, count in blocks]


def _evaluated_pairs(rows, reasons=None):
    return [
        (row.score, row.outcome) for row in rows
        if row.outcome is not None and (reasons is None or row.look_reason in reasons)
    ]


def _brier_against_climatology(training, evaluation):
    climatology = mean(outcome for _, outcome in training) if training else None
    if climatology is None or not evaluation:
        return None, None
    reference = mean((climatology - outcome)**2 for _, outcome in evaluation)
    brier = mean((score - outcome)**2 for score, outcome in evaluation)
    return reference, 1 - brier / reference if reference > 0 else None


def _stratified_metrics(train, evaluation, cutoff):
    strata = {}
    for name, reasons in (("all", None), ("non_alert", NON_ALERT_LOOKS), ("alert", {"alert"})):
        training = _evaluated_pairs(train, reasons)
        pairs = _evaluated_pairs(evaluation, reasons)
        climatology, skill = _brier_against_climatology(training, pairs)
        strata[name] = {
            "looks": len(pairs), "seen": sum(outcome for _, outcome in pairs),
            "brier_climatology": climatology, "brier_skill": skill, **_metrics(pairs, cutoff),
        }
    return strata


def report(path, percentile=0.95, threshold=None, held_out_from=None):
    """Evaluate eligible current slots, optionally with a chronological holdout."""
    if not 0 <= percentile <= 1 or (threshold is not None and not 0 <= threshold <= 1):
        raise ValueError("Percentile and threshold must be in [0, 1].")
    output = []
    for group, rows in sorted(_samples(path).items(), key=lambda item: str(item[0])):
        rows = [row for row in rows if row.score is not None]
        if not rows:
            continue
        train = [row for row in rows if held_out_from is None or row.time < held_out_from]
        evaluation = rows if held_out_from is None else [row for row in rows if row.time >= held_out_from]
        cutoff = _percentile((row.score for row in train), percentile)
        active = cutoff if threshold is None else threshold
        training_pairs = _evaluated_pairs(train)
        pairs = _evaluated_pairs(evaluation)
        comparable = [row for row in evaluation if row.baseline is not None and row.outcome is not None]
        baseline = [(row.baseline, row.outcome) for row in comparable]
        baseline_metrics = _metrics(baseline, 0.5) if baseline else None
        if baseline_metrics is not None:
            baseline_metrics["samples"] = len(baseline)
            baseline_metrics["model_brier_same_cases"] = mean((row.score - row.outcome)**2 for row in comparable)
        climatology_brier, _ = _brier_against_climatology(training_pairs, pairs)
        item = {
            "group": group, "samples": len(evaluation), "labels": len(pairs),
            "percentile_threshold": cutoff, "threshold": active,
            **_metrics(pairs, active),
            "thin_cloud_baseline": baseline_metrics,
            "strata": _stratified_metrics(train, evaluation, active),
        }
        if held_out_from is None:
            item["climatology_brier_in_sample"] = climatology_brier
        else:
            calibration_training = _evaluated_pairs(train, NON_ALERT_LOOKS)
            calibration_evaluation = _evaluated_pairs(evaluation, NON_ALERT_LOOKS)
            mapping = _fit_isotonic(calibration_training)
            calibrated = [
                (next((rate for upper, rate in mapping if score <= upper), mapping[-1][1]), y)
                for score, y in calibration_evaluation
            ] if mapping else []
            item.update({
                "held_out_from": held_out_from.isoformat(), "training_samples": len(train),
                "training_labels": len(training_pairs), "climatology_brier": climatology_brier,
                "calibration": mapping, "calibrated_metrics": _metrics(calibrated) if calibrated else None,
                "calibration_stratum": "non_alert", "calibration_training_labels": len(calibration_training),
                "calibration_evaluation_labels": len(calibration_evaluation),
            })
        output.append(item)
    return output


def descriptive_peak_quantiles(path, percentile=0.95):
    """Describe peak-score frequency without producing operational thresholds."""
    if not 0 <= percentile <= 1:
        raise ValueError("Percentile must be in [0, 1].")
    thresholds = []
    for group, rows in sorted(_samples(path).items(), key=lambda item: str(item[0])):
        revision, lat, lon, mode, phenomenon = group
        scores = [row.peak_score for row in rows if row.peak_score is not None]
        cutoff = _percentile(scores, percentile)
        if cutoff is not None and cutoff > 0:
            thresholds.append({
                "model_revision": revision, "lat": lat, "lon": lon, "mode": mode,
                "phenomenon": phenomenon, "peak_score_quantile": cutoff, "samples": len(scores),
            })
    return thresholds


def alert_thresholds(path, *, method="hybrid", as_of=None, held_out_from=None):
    """Return only cutoffs with positive held-out skill from sufficient labels."""
    from prediction.calibration import export_learned_cutoffs
    from prediction.thresholds import load_policy

    return export_learned_cutoffs(
        path, load_policy(), as_of or datetime.now(timezone.utc), method, held_out_from=held_out_from,
    )


def main():
    from prediction.calibration import calibration_report
    from prediction.observation_schedule import scheduled_looks
    from prediction.threshold_history import backfill, prune_samples, threshold_report
    from prediction.thresholds import THRESHOLD_MODES, load_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database")
    sub = parser.add_subparsers(dest="command", required=True)
    feedback = sub.add_parser("label")
    feedback.add_argument("run_id")
    feedback.add_argument("phenomenon")
    feedback.add_argument("outcome", choices=OUTCOMES)
    feedback.add_argument("--source", default="manual")
    feedback.add_argument("--look-reason", required=True, choices=LOOK_REASONS)
    labels = sub.add_parser("import-labels")
    labels.add_argument("csv")
    scheduled = sub.add_parser("scheduled-looks", help="Select fixed-cadence observations without reading scores.")
    scheduled.add_argument("--start", type=parse_at_time, required=True)
    scheduled.add_argument("--end", type=parse_at_time, required=True)
    scheduled.add_argument("--cadence-minutes", type=int, default=360)
    scheduled.add_argument("--site")
    archived = sub.add_parser("replay")
    archived.add_argument("run_id", nargs="?")
    archived.add_argument("--policy", choices=THRESHOLD_MODES)
    archived.add_argument("--start-at", type=parse_at_time)
    archived.add_argument("--as-of", type=parse_at_time)
    stats = sub.add_parser("report")
    stats.add_argument("--percentile", type=float, default=0.95)
    stats.add_argument("--threshold", type=float)
    stats.add_argument("--held-out-from", type=parse_at_time)
    calibration = sub.add_parser("calibration", help="Report chronological skill and the selected calibration pool.")
    calibration.add_argument("--as-of", type=parse_at_time)
    calibration.add_argument("--held-out-from", type=parse_at_time)
    alerts = sub.add_parser("alert-thresholds")
    alerts.add_argument("--method", choices=("hybrid", "adaptive"), default="hybrid")
    alerts.add_argument("--held-out-from", type=parse_at_time)
    alerts.add_argument("--as-of", type=parse_at_time)
    alerts.add_argument("--descriptive", action="store_true", help="Show peak-score frequencies without issuing cutoffs.")
    alerts.add_argument("--percentile", type=float, help="Peak quantile for --descriptive only (default .95).")
    thresholds = sub.add_parser("thresholds", help="Inspect indexed coverage, cutoff candidates and workload.")
    thresholds.add_argument("--window-days", type=int)
    thresholds.add_argument("--as-of", type=parse_at_time)
    migrate = sub.add_parser("migrate-thresholds", help="Backfill archived structured samples into the threshold index.")
    migrate.add_argument("--dry-run", action="store_true")
    sub.add_parser("prune-thresholds", help="Remove expired threshold index rows and snapshots. Preserve archived runs and feedback.")
    args = parser.parse_args()
    try:
        if args.command == "label":
            label(args.database, args.run_id, args.phenomenon, args.outcome, args.source, look_reason=args.look_reason)
            return
        if args.command == "import-labels":
            result = {"labels_imported": import_labels(args.database, args.csv)}
        elif args.command == "scheduled-looks":
            result = scheduled_looks(args.database, args.start, args.end, args.cadence_minutes, args.site)
        elif args.command == "replay":
            if args.run_id is not None:
                result = replay(args.database, args.run_id, args.policy)
            else:
                policy = load_policy()
                result = threshold_report(
                    args.database, policy, args.as_of or datetime.now(timezone.utc),
                    args.policy or policy.mode, replay=True, start_at=args.start_at,
                )
        elif args.command == "thresholds":
            from dataclasses import replace

            policy = load_policy()
            if args.window_days is not None:
                if args.window_days <= 0:
                    raise ValueError("Window days must be positive.")
                policy = replace(policy, history=replace(policy.history, window_days=args.window_days))
            result = threshold_report(args.database, policy, args.as_of or datetime.now(timezone.utc), policy.mode)
        elif args.command == "migrate-thresholds":
            result = backfill(args.database, dry_run=args.dry_run)
        elif args.command == "prune-thresholds":
            result = prune_samples(args.database, load_policy(), datetime.now(timezone.utc))
        elif args.command == "calibration":
            result = calibration_report(
                args.database, load_policy(), args.as_of or datetime.now(timezone.utc),
                held_out_from=args.held_out_from,
            )
        elif args.command == "alert-thresholds":
            if args.descriptive:
                result = {"report": "descriptive_peak_quantiles", "cohorts": descriptive_peak_quantiles(
                    args.database, args.percentile if args.percentile is not None else .95,
                )}
            else:
                if args.percentile is not None:
                    raise ValueError("--percentile requires --descriptive.")
                cutoffs = alert_thresholds(
                    args.database, method=args.method, as_of=args.as_of, held_out_from=args.held_out_from,
                )
                if not cutoffs:
                    raise ValueError("No cohort passed chronological holdout skill. Use calibration to see sample counts and skill.")
                result = {"report": "skill_checked_cutoffs", "method": args.method, "cutoffs": cutoffs}
        else:
            result = report(args.database, args.percentile, args.threshold, args.held_out_from)
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

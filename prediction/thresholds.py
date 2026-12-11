"""Versioned thresholds for interpreting atmospheric optics suitability scores."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from optics_models.combination import LOG_COMBINE_EPSILON

THRESHOLD_MODES = ("fixed", "adaptive", "hybrid", "disabled")
DEFAULT_POLICY_PATH = Path(__file__).with_name("phenomenon_thresholds.json")


@dataclass(frozen=True)
class HistorySettings:
    window_days: int = 90
    min_span_days: int = 30
    min_distinct_eligible_days: int = 20
    min_samples: int = 300
    min_expected_tail_samples: int = 20
    min_positive_samples: int = 100
    sample_interval_minutes: int = 60
    refresh_hours: int = 24
    snapshot_ttl_hours: int = 48
    retention_days: int = 180


@dataclass(frozen=True)
class CalibrationSettings:
    window_days: int = 180
    min_train_positive: int = 10
    min_train_negative: int = 10
    min_holdout_positive: int = 5
    min_holdout_negative: int = 5
    score_compatible_revisions: tuple[str, ...] = ()



@dataclass(frozen=True)
class PhenomenonThresholds:
    fixed_watch: float
    fixed_alert: float
    watch_floor: float
    alert_floor: float
    watch_quantile: float
    alert_quantile: float
    min_alert_input_quality: float = 0.6
    min_physical_support: float | None = None
    min_visibility: float | None = None
    notify: bool = True


@dataclass(frozen=True)
class ThresholdPolicy:
    version: str
    model_revision: str
    mode: str
    history: HistorySettings
    phenomena: dict[str, PhenomenonThresholds]
    overrides: tuple[dict, ...]
    fingerprint: str
    calibration: CalibrationSettings = CalibrationSettings()

    def resolve(self, phenomenon: str, site: str, weather_mode: str, lead_hours: float) -> PhenomenonThresholds:
        options = self.phenomena[phenomenon]
        for key in ((None, None), (None, lead_hours), (site, None), (site, lead_hours)):
            for override in self.overrides:
                if (
                    override["phenomenon"] == phenomenon and override["mode"] == weather_mode
                    and (override.get("site"), override.get("lead_hours")) == key
                ):
                    options = replace(options, **override["thresholds"])
        return options


@dataclass(frozen=True)
class GateEvidence:
    geometry_eligible: bool | None = None
    required_ingredient: bool | None = None
    essential_input: bool | None = None
    input_quality: float | None = None
    physical_support: float | None = None
    visibility: float | None = None


@dataclass(frozen=True)
class ThresholdSnapshot:
    snapshot_id: str
    reference_as_of: str
    cohort: str
    reference_window_days: int
    history_samples: int = 0
    distinct_eligible_days: int = 0
    positive_samples: int = 0
    span_days: float = 0.0
    watch_value: float | None = None
    alert_value: float | None = None
    watch_ties: int = 0
    alert_ties: int = 0
    fallback_reason: str | None = None
    eligible_fraction: float | None = None
    gap_days: int = 0


def normalize_threshold_mode(value: str) -> str:
    if value not in THRESHOLD_MODES:
        raise ValueError(f"Unknown threshold mode {value!r}. Expected {', '.join(THRESHOLD_MODES)}.")
    return value


def _options(raw: object, base: PhenomenonThresholds | None = None) -> PhenomenonThresholds:
    names = {item.name for item in fields(PhenomenonThresholds)}
    if not isinstance(raw, dict) or raw.keys() - names:
        raise ValueError("Unknown or invalid threshold setting.")
    for key, value in raw.items():
        if key == "notify":
            if type(value) is not bool:
                raise ValueError("Threshold notify must be a boolean.")
        elif value is None and key in {"min_physical_support", "min_visibility"}:
            continue
        elif not isinstance(value, (int, float)) or type(value) is bool or not 0 <= value <= 1:
            raise ValueError(f"Threshold {key} must be a finite number in [0, 1].")
    try:
        option = PhenomenonThresholds(**raw) if base is None else replace(base, **raw)
    except TypeError as exc:
        raise ValueError("Missing required phenomenon thresholds.") from exc
    if not (
        0 < option.watch_floor <= option.fixed_watch < option.fixed_alert <= 1
        and option.watch_floor <= option.alert_floor <= option.fixed_alert
        and 0 < option.watch_quantile < option.alert_quantile < 1
    ):
        raise ValueError("Invalid ordering of thresholds, floors or quantiles.")
    return option


def load_policy(path: str | Path | None = None) -> ThresholdPolicy:
    from prediction.pipeline import SUPPORTED_PHENOMENA
    from prediction.verification import MODEL_REVISION

    path = Path(path or os.getenv("ATMOSPHERIC_OPTICS_THRESHOLD_CONFIG") or DEFAULT_POLICY_PATH)
    try:
        raw = json.loads(path.expanduser().read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Unable to load the threshold policy at {path}.") from exc
    if not isinstance(raw, dict) or type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ValueError("Unsupported threshold policy schema.")
    if raw.get("model_revision") != MODEL_REVISION:
        raise ValueError("Threshold policy model revision does not match the predictor.")
    if not isinstance(raw.get("policy_version"), str) or not raw["policy_version"].strip():
        raise ValueError("Threshold policy requires a version.")
    mode = normalize_threshold_mode(raw.get("mode", "fixed"))
    if raw.keys() - {"schema_version", "policy_version", "model_revision", "mode", "history", "calibration", "defaults", "phenomena", "overrides"}:
        raise ValueError("Unknown threshold policy setting.")
    history = raw.get("history", {})
    if (
        not isinstance(history, dict) or history.keys() - {item.name for item in fields(HistorySettings)}
        or any(type(value) is not int or value <= 0 for value in history.values())
    ):
        raise ValueError("History settings must be known positive integers.")
    history = HistorySettings(**history)
    calibration = raw.get("calibration", {})
    if not isinstance(calibration, dict) or calibration.keys() - {item.name for item in fields(CalibrationSettings)}:
        raise ValueError("Invalid calibration settings.")
    compatible = calibration.get("score_compatible_revisions", [])
    limits = {key: value for key, value in calibration.items() if key != "score_compatible_revisions"}
    if (
        not isinstance(compatible, list) or any(not isinstance(item, str) or not item.strip() for item in compatible)
        or any(type(value) is not int or value <= 0 for value in limits.values())
    ):
        raise ValueError("Calibration limits must be positive integers and compatible revisions must be named strings.")
    calibration = CalibrationSettings(**limits, score_compatible_revisions=tuple(compatible))
    defaults = raw.get("defaults", {})
    if not isinstance(defaults, dict) or defaults.keys() - {"min_alert_input_quality", "min_physical_support", "min_visibility", "notify"}:
        raise ValueError("Invalid global threshold defaults.")
    configurations = raw.get("phenomena")
    if not isinstance(configurations, dict) or configurations.keys() != set(SUPPORTED_PHENOMENA):
        raise ValueError("Threshold policy must cover exactly the supported phenomena.")
    phenomena = {}
    for name, settings in configurations.items():
        if not isinstance(settings, dict):
            raise ValueError(f"Invalid threshold settings for {name}.")
        phenomena[name] = _options({**defaults, **settings})

    overrides = raw.get("overrides", [])
    if not isinstance(overrides, list):
        raise ValueError("Threshold overrides must be a list.")
    keys = set()
    for entry in overrides:
        if (
            not isinstance(entry, dict) or entry.keys() - {"phenomenon", "mode", "site", "lead_hours", "thresholds"}
            or not isinstance(entry.get("phenomenon"), str) or entry["phenomenon"] not in phenomena
            or entry.get("mode") not in ("observed", "forecast")
        ):
            raise ValueError("Invalid threshold override selector.")
        site, lead = entry.get("site"), entry.get("lead_hours")
        if site is not None and (not isinstance(site, str) or not site.strip()):
            raise ValueError("Site override must use a nonempty site ID.")
        if lead is not None and (type(lead) not in {int, float} or not 0 <= lead <= 3):
            raise ValueError("Lead override must be a finite offset in [0, 3].")
        key = (entry["phenomenon"], entry["mode"], site, lead)
        if key in keys:
            raise ValueError("Duplicate threshold override.")
        keys.add(key)
        _options(entry.get("thresholds"), phenomena[entry["phenomenon"]])
    policy = ThresholdPolicy(
        raw["policy_version"], MODEL_REVISION, mode, history, phenomena, tuple(overrides),
        fingerprint(raw), calibration,
    )
    # A separately valid pair of overrides can be incompatible after merging.
    for name, weather, site, lead in keys:
        sites = {site, *(key[2] for key in keys if key[:2] == (name, weather))}
        leads = {lead, *(key[3] for key in keys if key[:2] == (name, weather))}
        for candidate_site in sites:
            for candidate_lead in leads:
                _options(asdict(policy.resolve(name, candidate_site or "", weather, candidate_lead if candidate_lead is not None else -1)))
    return policy


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


def evaluate_threshold(
    score: float,
    gates: GateEvidence,
    options: PhenomenonThresholds,
    requested_method: str,
    snapshot: ThresholdSnapshot | None = None,
    fallback_reason: str | None = None,
    *,
    skill: Mapping | None = None,
) -> dict[str, object]:
    """Evaluate one full-precision, temporally resolved suitability score."""
    method = requested_method
    watch, alert = options.fixed_watch, options.fixed_alert
    if requested_method in {"hybrid", "adaptive"}:
        if skill is None or skill.get("status") != "passed":
            method = "fixed"
            fallback_reason = (
                skill["status"] if skill is not None else fallback_reason
                or (snapshot.fallback_reason if snapshot and snapshot.fallback_reason else "insufficient_calibration")
            )
        else:
            alert = skill["threshold"]
            if snapshot is not None and snapshot.fallback_reason is None and snapshot.watch_value is not None:
                watch = snapshot.watch_value
            if requested_method == "hybrid":
                watch = max(watch, options.watch_floor)
            watch = min(watch, alert)

    reasons = []
    level = "none"
    valid = math.isfinite(score) and 0 <= score <= 1
    if method == "disabled":
        reasons.append("policy_disabled")
    elif not valid:
        reasons.append("invalid_score")
    elif gates.geometry_eligible is False:
        reasons.append("geometry_blocked")
    elif gates.required_ingredient is False:
        reasons.append("required_ingredient_absent")
    elif score <= LOG_COMBINE_EPSILON or score < watch:
        reasons.append("below_watch")
    else:
        level = "watch"
        reasons.append("watch_threshold_met")

    checks = []
    if gates.geometry_eligible is None or gates.required_ingredient is None:
        checks.append("missing_gate_evidence")
    if gates.essential_input is not True:
        checks.append("missing_essential_input")
    if gates.input_quality is None:
        if "missing_gate_evidence" not in checks:
            checks.append("missing_gate_evidence")
    elif gates.input_quality < options.min_alert_input_quality:
        checks.append("low_input_quality")
    for value, minimum, reason in (
        (gates.physical_support, options.min_physical_support, "required_ingredient_absent"),
        (gates.visibility, options.min_visibility, "required_ingredient_absent"),
    ):
        if minimum is not None:
            if value is None:
                reason = "missing_gate_evidence"
            elif value >= minimum:
                continue
            if reason not in checks:
                checks.append(reason)

    if level == "watch":
        if score < alert:
            reasons.append("below_alert")
        elif checks:
            reasons.extend(checks)
        else:
            level = "alert"
            reasons.append("alert_threshold_met")

    deliverable = (
        requested_method not in {"disabled", "adaptive"} and options.notify and valid and score > LOG_COMBINE_EPSILON
        and gates.geometry_eligible is True and gates.required_ingredient is True and not checks
    )
    decision = {
        "level": level,
        "notification_eligible": level == "alert" and deliverable,
        "gates_allow_notification": deliverable,
        "score": score if valid else None,
        "watch_threshold": watch if method != "disabled" else None,
        "alert_threshold": alert if method != "disabled" else None,
        "requested_method": requested_method,
        "effective_method": method,
        "fallback_reason": fallback_reason,
        "history_samples": snapshot.history_samples if snapshot else 0,
        "geometry_eligible": gates.geometry_eligible,
        "gates": asdict(gates),
        "reason_codes": reasons,
    }
    if requested_method in {"hybrid", "adaptive"} and skill is not None:
        decision["skill"] = dict(skill)
    if snapshot is not None:
        decision["reference"] = asdict(snapshot)
        decision["reference"].update(watch_quantile=options.watch_quantile, alert_quantile=options.alert_quantile)
        decision["equal_cutoffs"] = watch == alert
    return decision

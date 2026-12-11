"""Run a reproducible workload replay on synthetic, unlabeled threshold samples."""

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile

from prediction.threshold_history import (
    ThresholdCohort, _ensure_schema, make_sample, store_samples, threshold_report,
)
from prediction.thresholds import GateEvidence, load_policy


def main() -> None:
    policy = load_policy()
    end = datetime(2026, 12, 10, tzinfo=timezone.utc)
    first = end - timedelta(days=52)
    cohort = ThresholdCohort(
        policy.model_revision, "synthetic", "example-field", (30.0, -95.0), "observed", "halo", 0.0, 60,
    )
    with tempfile.TemporaryDirectory() as directory:
        journal = Path(directory) / "workload.sqlite"
        with sqlite3.connect(journal) as connection:
            _ensure_schema(connection)
            samples = []
            for hour in range(52 * 24):
                issued = first + timedelta(hours=hour)
                # Deliberate zeros and invalid inputs test reference coverage.
                score = 0.0 if hour % 9 < 2 else ((hour * 79) % 1000) / 1000
                gates = GateEvidence(True, score > 0, hour % 31 != 0, 0.55 if hour % 13 == 0 else 0.9)
                sample = make_sample(
                    cohort, issued, issued, score, {"score": score, "gates": asdict(gates)}, [], scheduled=True,
                )
                samples.append((str(hour), sample))
            for run_id, sample in samples:
                store_samples(connection, run_id, [sample])
        [report] = threshold_report(journal, policy, end, "hybrid", replay=True)
    summary = {
        "samples": report["samples"], "eligible": report["eligible"], "zero_scores": report["zero_scores"],
        "current_reference": report["reference"],
        "workload": {
            name: {key: values[key] for key in (
                "alert_candidates", "gate_qualified", "episodes", "alerts_per_day",
            )}
            for name, values in report["workload"].items()
        },
    }
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

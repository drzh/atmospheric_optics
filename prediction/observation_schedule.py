"""Select past scheduled requests by time, without exposing their scores."""

from contextlib import closing
from datetime import datetime
import json

from prediction.threshold_history import SCHEMA_VERSION, _open_readonly, _time_bin, utc_text


def scheduled_looks(path, start, end, cadence_minutes=360, site=None):
    if start is None or end is None or end <= start or cadence_minutes <= 0:
        raise ValueError("Provide an increasing UTC time range and positive observation cadence.")

    requests = {}
    with closing(_open_readonly(path)) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='threshold_samples'").fetchone():
            return []
        rows = connection.execute("""
            SELECT run_id, cohort_data, valid_at
            FROM threshold_samples
            WHERE schema_version = ? AND scheduled = 1 AND valid_at >= ? AND valid_at < ?
              AND json_extract(cohort_data, '$.lead_hours') = 0
            ORDER BY valid_at, issued_at, run_id
        """, (SCHEMA_VERSION, utc_text(start), utc_text(end)))
        for run_id, raw_cohort, valid_at in rows:
            cohort = json.loads(raw_cohort)
            if site is not None and cohort["site_id"] != site:
                continue
            moment = utc_text(_time_bin(datetime.fromisoformat(valid_at), cadence_minutes))
            key = (cohort["site_id"], tuple(cohort["location"]), cohort["weather_mode"], moment)
            selected = requests.setdefault(key, {
                "run_id": run_id, "site": cohort["site_id"], "location": cohort["location"],
                "mode": cohort["weather_mode"], "cadence_start": moment, "valid_at": valid_at,
                "look_reason": "scheduled", "phenomena": [],
            })
            if selected["run_id"] == run_id:
                selected["phenomena"].append(cohort["phenomenon"])
    for request in requests.values():
        request["phenomena"] = sorted(set(request["phenomena"]))
    return list(requests.values())

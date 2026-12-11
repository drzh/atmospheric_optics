# Atmospheric optics threshold policy

The predictor reports suitability scores with a separate input-quality estimate. The threshold decision uses the full-precision slot score, its input quality, and evidence from the spatial or directional samples that contributed to that score. The existing score, confidence, and model revision are preserved.

## Use

- Python accepts `threshold_mode` and `threshold_site` on `predict_all`.
- The CLI accepts `--threshold-mode fixed|hybrid|adaptive|disabled`. Its existing `--site` value supplies a site ID when a threshold policy is selected.
- The HTTP `/predict` endpoint accepts `threshold_mode` and `threshold_site`. Policy file paths are configured by the server.
- Set `ATMOSPHERIC_OPTICS_THRESHOLD_CONFIG` to use a local policy file. The packaged policy covers all 17 phenomena and uses `fixed` when a mode is unspecified. Output includes decisions when a mode or policy file is supplied.

The decisions `none`, `watch`, and `alert` apply individually to the current, peak, and timeline slots. A watch is passive. An alert decision can qualify for delivery when gates and the separate alert service's delivery policy pass. The dashboard JSON includes the slot time, score, cutoff, gate evidence, input quality, and fallback reason.

## Configuration and rationale

The [packaged policy](../prediction/phenomenon_thresholds.json) contains the fixed watch and alert cutoffs, the hybrid floors, and the historical quantiles for each phenomenon. These cutoffs are engineering priors for the pilot. Enable email individually after reviewing the outcomes and watch volume for that phenomenon, site, weather mode, and model revision.

Local files use the same schema and model revision. The override order is site + weather mode + lead, site + weather mode, weather mode + lead, weather mode, then the phenomenon defaults. This entry belongs in the policy's `overrides` array.

```json
{
  "phenomenon": "halo",
  "site": "field-a",
  "mode": "observed",
  "lead_hours": 0.5,
  "thresholds": {
    "fixed_alert": 0.5,
    "min_alert_input_quality": 0.7
  }
}
```

- Fixed mode applies the configured cutoffs.
- Hybrid mode selects its alert cutoff by training F1 with the configured alert floor. The historical watch quantile can supply the watch cutoff when its reference passes the coverage checks. The watch cutoff stays at or below the alert cutoff.
- Adaptive mode uses the same training F1 rule without the hybrid floor. Its decisions are ineligible for delivery.
- Disabled mode emits inactive decisions. It skips threshold-history collection.

Unknown source evidence can allow a watch when the score passes, while alerts require known evidence and sufficient slot input quality. Optional minimum P/V values use conservative minima across positive-weight, positive-scoring contributors. Measured or modeled dry antisource samples can contribute true zero scores to the reference distribution. Center rain is insufficient to qualify a directional bow.

## Journal and historical thresholds

The journal records scheduled and manual threshold samples for current requests. Cohorts isolate exact coordinates, the supplied site ID, mode, revision, scoring profile, exact lead, and cadence. The scoring profile represents spatial resolution, lightweight mode, regional weather, and the evaluated timeline. A UTC cadence bin prefers the first scheduled sample, with the earliest manual sample as fallback if there is no scheduled one. The index retains ineligible samples for auditing and excludes them when deriving quantiles.

References use only earlier issue bins and a rolling 90-day lookback. Defaults require 30 days of span, 20 eligible days, at least 300 eligible samples, at least 100 positive samples, and 20 nominal upper-tail samples. For example, P97 requires at least 667 eligible samples and P98 requires at least 1,000. A degenerate, missing, stale, or insufficient score reference uses the fixed watch cutoff. Learned alerts additionally require an independent skill check on labeled data, regardless of the score-reference coverage. Snapshots are keyed by cohort, policy fingerprint, and the refresh time, which defaults to a UTC day. The default TTL is 48 hours.

```bash
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" migrate-thresholds --dry-run
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" thresholds --window-days 90
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" replay --policy hybrid
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" replay RUN_ID --policy fixed
python3 -m scripts.controlled_threshold_replay
```

Before writing an index migration, create a private SQLite backup using the SQLite online backup API or `sqlite3 FILE '.backup PRIVATE_BACKUP'`. Run `migrate-thresholds` without `--dry-run` to backfill archived structured samples. Earlier runs without gate evidence remain readable and are counted as legacy unknowns. Existing `label` and `report` commands still use current-slot observations. `prune-thresholds` applies the configured index retention, 180 days by default, while preserving the archived runs and labels.

The threshold report summarizes coverage, zeros, score quantiles, candidate rates, gate-qualified rates, and episodes. Chronological replay compares the historical 0.8 cutoff, fixed priors, and the selected policy using only earlier history at each replay step. These are workload estimates. Labeled holdout data are required for estimates of forecast skill.

### Observation labels

Label a current forecast slot with `label RUN_ID halo seen --look-reason scheduled`. Use `alert`, `scheduled`, `incidental`, or `camera` for new observations. Existing labels retain the reason `unknown`. For CSV imports, include `run_id,phenomenon,outcome,source,look_reason`.

To collect score-independent looks, choose a fixed cadence before viewing the dashboard and keep scheduled looks even when conditions are poor. `scheduled-looks --start START --end END --cadence-minutes 360` lists the first scheduled request in each six-hour UTC block per site and mode, without scores. This also gives camera reviewers run IDs for fixed review times.

The verification report shows all, non-alert, and alert strata with number of looks, number seen, and Brier skill against climatology. Isotonic fitting uses scheduled, camera, and incidental looks only. Incidental observations can still be selective, so plan regular observation or fixed camera reviews.

### Pooled calibration

Run `calibration --held-out-from TIME` for held-out counts, Brier skill, and the chosen pooling level for each phenomenon. Pools keep the phenomenon, weather mode, and score profile fixed. The lookup tries site and lead bucket, lead bucket across sites, then phenomenon and mode across sites and leads. Forecast leads use 0–6, over 6–24, and over 24 hours. Each pool uses at most one prediction per site and valid UTC minute, selected by lead and issue time.

Defaults require 10 positive and 10 negative training looks and five of each on the holdout. Without a supplied split, the holdout covers the latest 30% of observed UTC dates. By default, a model revision starts with fresh calibration. Set `calibration.score_compatible_revisions` to an explicit list only after establishing that the earlier revisions share the current score scale.

Calibration pairs non-alert labels with indexed predictions for the same site, coordinates, phenomenon, and valid UTC minute. Forecasts must have been issued before their valid time. A prediction that crosses the train/holdout boundary is excluded. Current-slot legacy outcomes remain available in the verification report.

### Learned alert cutoffs

For a learned mode, the alert cutoff maximizes F1 on chronologically earlier non-alert observations, with the configured quality and physical gates applied. Ties favor the higher cutoff. The untouched holdout must meet the configured class minimums and yield positive Brier skill against the training climatology. The decision reports a fixed fallback and its reason if either requirement fails.

Run `alert-thresholds --held-out-from TIME` for skill-approved cutoffs and the corresponding holdout precision, recall, TP, FP, FN, and alerts per observed day. The command exits with an error if no cohort passes. `alert-thresholds --descriptive --percentile 0.95` reports frequencies without producing an operational cutoff. The deployment uses the predictor’s slot decisions, so an exported report is unnecessary for activation.

### API and retention

The CLI journals when `ATMOSPHERIC_OPTICS_JOURNAL` points to a writable file. HTTP requests read existing threshold history without writing journal rows by default. Set `ATMOSPHERIC_OPTICS_API_JOURNAL=1` on the server to allow writes. Each process serializes writes over one SQLite connection using WAL mode and a busy timeout.

The private journal contains exact latitude and longitude, site ID where provided, issue and valid times, weather inputs and source timestamps, scores, decisions and thresholds, and any observation labels. Keep the database and its WAL sidecars in a private directory.

A daily entry can prune expired index rows and snapshots. This example assumes the deployment path, journal path, and Python executable are set locally.

```cron
17 03 * * * cd /path/to/repo && /usr/bin/python3 -m prediction.verification /private/optics.sqlite prune-thresholds
```

The retention command keeps archived runs and outcome labels so they remain available for evaluation and replay. The database can continue growing as runs accumulate.

## Alert service pilot

Set the alert target’s `threshold_mode` to `fixed` for the pilot. To evaluate a learned policy, supply `--threshold-mode hybrid` to the prediction CLI. The scheduled launcher sets `ATMOSPHERIC_OPTICS_THRESHOLD_COLLECTION=scheduled` so the cadence index can distinguish scheduled samples. The alert service selects the best qualified slot, applies explicit cutoff overrides to that slot's score and gates, and logs why delivery was suppressed. The configured site continues with shadow delivery and an empty phenomenon opt-in list.

The service groups candidate alerts into the existing per-run digest. Once delivery is enabled, episodes suppress duplicates, clear after two valid below-watch runs or a hard failure, and enforce the configured cooldown, quiet hours, and rolling daily candidate cap.

## Implementation and verification

The incremental optics patch starts from the post-physics working tree based on commit `40aa4424bf9c129598d3547c0f7fa2b76ec3573b` with model revision `physics-2026-12-10-r2`. The sibling patch starts from its pre-policy working tree based on `d2d7be2185797e5b15dbbfb62fc945899b295ff5`. The initial policy version was `thresholds-2026-12-v1`. The skill gate and fixed default use `thresholds-2026-12-v2`. The patches omit local configuration, the private journal, and deployment state.

Run `python3 -m pytest -q` in each checkout. The synthetic A–H score comparison still matches the post-physics baseline. The first scheduled shadow run archived 102 samples across 17 phenomena and six leads and sent no email. The journal still lacks representative labeled coverage for calibration.

The synthetic 52-day halo replay includes 1,248 samples, 1,207 eligible samples, and 269 eligible zero scores. Its final historical P97 is 0.958. Without labels, chronological replay falls back to the fixed priors for the learned modes. These counts describe the synthetic workload.

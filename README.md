# Atmospheric Optics Predictor

Predict atmospheric optical phenomena from live weather inputs for both solar and lunar illumination modes.

The current implementation combines:

- weather ingestion from forecast and observed sources
- solar and lunar position calculation
- derived feature engineering with multi-layer ice support and wind stability
- smooth quantitative probability models with weighted log combination
- deterministic WMO cloud classification from GOES and METAR observations
- adaptive km-based spatial sampling with distance and directional weighting
- asymmetric peak-preserving temporal smoothing across the output timeline
- CLI and HTTP API entry points

Single-location predictions are returned as a top-level object with `generated_at`, `request`, `sources`, `clouds`, `celestial`, and `phenomena`. Multi-location CLI runs return a top-level `locations` array; each entry contains `site`, `location`, and a nested single-location `prediction` payload. Each phenomenon entry contains nested `current`, `peak`, and `timeline` objects so the format can grow cleanly as new phenomena, data sources, cloud layers, and supporting metadata are added. Numeric values are rounded to 3 decimal places where applicable, and source timestamps are emitted in UTC. When requested, the payload also includes per-phenomenon `debug` terms for the physical (`P`), visibility (`V`), and geometry (`G`) components.

## Supported Phenomena

Solar mode:

- `halo`
- `parhelia`
- `cza`
- `circumhorizontal_arc`
- `upper_tangent_arc`
- `sun_pillar`
- `crepuscular_rays`
- `rainbow`
- `fogbow`
- `solar_corona`
- `anticrepuscular_rays`
- `secondary_rainbow`

Lunar mode:

- `lunar_halo`
- `paraselenae`
- `lunar_pillar`
- `lunar_corona`
- `moonbow`

Solar corona, anticrepuscular rays, and secondary rainbows are implemented, bringing the default combined output to 17 phenomena. The [implementation guide](docs/new-phenomena-implementation-2026-10-24.md) describes models, data inputs, and examples; the earlier [feasibility review](docs/new-phenomena-feasibility-2026-10-24.md) records the candidate assessment.

## Weather Modes

- `forecast`
  Uses NOAA GFS forecast data, including short-horizon timeline sampling.
- `observed`
  Uses GOES cloud-layer products, GOES cloud optical depth when available, nearby METAR observations, and GFS upper-air fallback fields.
  If GOES optical-depth data is unavailable, the pipeline falls back to a GFS condensate proxy and then to the legacy cirrus-coverage approximation.

## Project Layout

```text
weather_sources -> features -> (clouds + astronomy + optics_models) -> prediction -> cli/api
```

Key modules:

- `weather_sources/snapshots.py`: GFS, GOES, METAR, cache cleanup, and source attribution
- `features/extraction.py`: normalized and derived model inputs
- `features/ice_clouds.py`: thin-cirrus and ice-presence features
- `features/cloud_dynamics.py`: plate-alignment and cloud-variability features
- `clouds/`: deterministic WMO cloud classification
- `optics_models/`: quantitative optical-phenomenon probability models
- `optics_models/combination.py`: weighted log combination helper
- `astronomy/`: solar and lunar position helpers
- `interfaces/parameters.py`: shared CLI/API parameter parsing
- `prediction/pipeline.py`: end-to-end orchestration and output shaping
- `prediction/spatial_sampling.py`: adaptive nearby-grid sampling
- `prediction/temporal_smoothing.py`: timeline smoothing and peak selection
- `cli/command.py`: command-line interface
- `api/server.py`: HTTP API

## Requirements

Use Python 3.10 or later. From the repository root, install the project and its weather, API, and test extras.

```bash
python3 -m pip install -e ".[all]"
```

Forecast mode requires the system executable `wgrib2` to decode NOAA GRIB2 data. Install it on `PATH` or set `WGRIB2_BIN` to its executable path. Observed mode can continue with satellite and station data when the decoder is unavailable.

## Quick Start

Run commands from the repo root:

```bash
python3 cli/command.py --lat 32.8 --lon -96.8
```

Multiple locations:

```bash
python3 cli/command.py --lat 32.847,30.46 --lon=-96.806,-97.80 --site Dallas,Austin
```

Important:

- The CLI and API default to the current UTC time, but `--at-time` / `at_time` can override that.
- Output can change from run to run as source data and solar geometry change.

## CLI Usage

Default forecast mode, including both solar and lunar phenomena in one payload:

```bash
python3 cli/command.py --lat 32.8 --lon -96.8
```

Solar-only or lunar-only mode:

```bash
python3 cli/command.py --lat 32.8 --lon -96.8 --illumination solar
python3 cli/command.py --lat 32.8 --lon -96.8 --illumination lunar
```

Explicit forecast mode:

```bash
python3 cli/command.py --lat 32.8 --lon -96.8 --mode forecast
```

Observed mode:

```bash
python3 cli/command.py --lat 32.8 --lon -96.8 --mode observed
```

Keep downloaded artifacts:

```bash
python3 cli/command.py --lat 32.8 --lon -96.8 --mode observed --keep-downloaded-files
python3 cli/command.py --lat 32.8 --lon -96.8 --mode forecast --download-dir data_cache/custom
```

CLI options:

- `--lat`: latitude in decimal degrees; repeat the option or use comma-separated values for multiple locations
- `--lon`: longitude in decimal degrees; repeat the option or use comma-separated values for multiple locations. Use `--lon=-96.8,-97.8` for comma-separated negative longitudes.
- `--site`: optional site names matching `--lat` / `--lon`; defaults to `NA`
- `--mode`: `forecast` or `observed`
- `--illumination`: `solar`, `lunar`, or `solar,lunar`; defaults to `solar,lunar`
- `--at-time`: optional ISO 8601 prediction time
- `--time-window-hours`: optional comma-separated offsets in hours such as `0,0.25,0.5,1`
- `--phenomena`: optional comma-separated subset such as `halo,fogbow`
- `--spatial-resolution-km`: optional 3x3 sample spacing inside the adaptive spatial radius
- `--lightweight`: skip spatial sampling and evaluate only the center point
- `--debug`: include per-phenomenon `P`/`V`/`G` model terms in the output
- `--keep-downloaded-files`: retain downloaded weather-source artifacts
- `--download-dir`: custom artifact directory

Default artifact directories:

- forecast: `data_cache/noaa_gfs`
- observed: `data_cache/nws_observations`

Cache behavior:

- Downloaded artifact directories are treated as short-lived caches rather than permanent archives.
- Forecast cache files are pruned to the active `time_window_hours` for the current request.
- Observed-mode cached GOES and persisted observation files are pruned once they age out of the active time scale.
- Transient GOES download folders are removed automatically when files are not being persisted.
- In the sibling deployment, a daily cron maintenance job also prunes old user-owned scratch entries to keep temporary download directories from accumulating indefinitely.

## Output Format

The predictor returns one JSON object per request:

```json
{
  "generated_at": "2026-04-07T18:00:04Z",
  "request": {
    "location": {
      "lat": 32.8,
      "lon": -96.8
    },
    "mode": "forecast",
    "prediction_time": "2026-04-07T18:00:00Z",
    "time_window_hours": [0, 1, 2, 3],
    "options": {
      "lightweight": false,
      "debug": false,
      "illumination": "solar,lunar",
      "phenomena": ["halo", "fogbow"]
    }
  },
  "sources": [
    {
      "id": "gfs",
      "label": "GFS",
      "kind": "forecast_model",
      "timestamp": "20260407 12z f006"
    }
  ],
  "clouds": {
    "schema_version": "1.0",
    "sources": {
      "goes": false,
      "metar": false
    },
    "cloud_layers": []
  },
  "celestial": {
    "sun": {
      "altitude": 20.0
    }
  },
  "phenomena": [
    {
      "id": "halo",
      "label": "Halo",
      "category": "ice_crystal",
      "current": {
        "probability": 0.178,
        "confidence": 0.925,
        "confidence_components": {
          "data": 0.901,
          "spatial": 0.992,
          "temporal": 0.944,
          "feature": 0.874
        },
        "reason": "Thin icy cirrus with visible sun and favorable solar elevation supports halo formation.",
        "spatial_context": {
          "radius_km": 40.0,
          "aggregation": "weighted_blend",
          "center_probability": 0.181,
          "mean_probability": 0.178,
          "max_probability": 0.214,
          "min_probability": 0.146,
          "spatial_variance": 0.001,
          "spatial_consistency": 0.999,
          "spatial_gradient": 0.068,
          "edge_signal": 0.033
        }
      },
      "peak": {
        "probability": 0.251,
        "time": "2026-04-07T20:00:00Z"
      },
      "timeline": [
        {
          "label": "now",
          "offset_hours": 0,
          "probability": 0.178
        },
        {
          "label": "1h",
          "offset_hours": 1,
          "probability": 0.214
        },
        {
          "label": "2h",
          "offset_hours": 2,
          "probability": 0.251
        },
        {
          "label": "3h",
          "offset_hours": 3,
          "probability": 0.239
        }
      ]
    },
    {
      "id": "fogbow",
      "label": "Fogbow",
      "category": "water_droplet",
      "current": {
        "probability": 0.488,
        "confidence": 0.942,
        "reason": "Fog or mist with visible sun and low visibility favors fogbow formation."
      },
      "peak": {
        "probability": 0.548,
        "time": "2026-04-07T21:00:00Z"
      },
      "timeline": [
        {
          "label": "now",
          "offset_hours": 0,
          "probability": 0.488
        },
        {
          "label": "1h",
          "offset_hours": 1,
          "probability": 0.522
        }
      ]
    }
  ]
}
```

Top-level fields:

- `generated_at`: UTC timestamp for when the predictor finished building the payload.
- `request`: normalized request metadata, including the resolved location, mode, illumination, prediction time, requested horizon, and runtime options.
- `sources`: list of source objects used for the prediction. Each source has `id`, `label`, `kind`, and `timestamp`.
- `clouds`: WMO cloud classification payload with `schema_version`, source booleans, and zero or more independent `cloud_layers`.
- `celestial`: active solar and/or lunar altitude metadata used by the geometry models.
- `phenomena`: list of per-phenomenon result objects. A list is used instead of top-level keyed fields so the format can grow without changing the surrounding envelope.

For multi-location CLI runs, the top-level object contains:

- `generated_at`: timestamp copied from the generated predictions.
- `request.locations`: ordered list of requested `{site, lat, lon}` entries.
- `locations`: ordered result entries with `site`, `location`, and nested `prediction` fields.

Each `clouds.cloud_layers` entry contains:

- `layer_id`, `wmo_genus`, `wmo_code`, and `altitude_category`
- `coverage`, `cloud_base_m`, and `cloud_top_m`
- `confidence`
- `evidence`, with the METAR and GOES observations used by the deterministic classifier

Each phenomenon entry contains:

- `id`, `label`, and `category`
- `current`: the current-site probability, confidence, reason text, `spatial_context`, and optional `debug`
- `peak`: the strongest timeline slot with nested `probability` and `time`
- `timeline`: ordered per-slot probabilities, each with `label`, `offset_hours`, and `probability`

Notes:

- `timeline` values are temporally smoothed across the requested horizon with an asymmetric kernel that preserves sharp onset and slower decay.
- `peak.time` stays pinned to the raw peak slot when the unsmoothed peak already exceeds `0.6`.
- `confidence_components` breaks the final confidence into explicit data, spatial, temporal, and feature terms.
- `spatial_context` summarizes the weighted 3x3 sampling field for that phenomenon.
- `debug` is optional and only appears when the CLI/API `debug` flag is enabled.

### Using Spatial Context

`spatial_context` is meant to answer a different question than `current.probability`.

- `current.probability` is the final site-level score after spatial aggregation.
- `spatial_context` explains whether that score comes from a broad favorable field, a localized pocket, or a structured cloud pattern near the site.

Field meanings:

- `radius_km`: the adaptive radius of influence used for the weighted 3x3 sampling field.
- `aggregation`: the current spatial merge rule. It is `weighted_blend`, which combines weighted mean support and weighted local peaks.
- `center_probability`: the raw model probability at the requested latitude/longitude.
- `mean_probability`: the weighted mean of the sampled neighborhood.
- `max_probability`: the strongest raw sampled probability among points with positive sampling weight.
- `min_probability`: the weakest raw sampled probability among points with positive sampling weight.
- `spatial_variance`: how uneven the neighborhood is. Higher values mean the favorable signal is patchy or sharply changing across the grid.
- `spatial_consistency`: `1 - spatial_variance`, clamped to `0..1`. Higher values mean neighboring points agree more strongly.
- `spatial_gradient`: `max_probability - min_probability`, useful for spotting sharp nearby transitions.
- `edge_signal`: `max_probability - center_probability`, useful for spotting stronger nearby pockets than the exact site.

How to interpret it:

- If `center_probability`, `mean_probability`, and `max_probability` are all similar and `spatial_consistency` is high, the phenomenon is spatially broad and stable near the site.
- If `max_probability` is much higher than `center_probability`, a stronger signal exists nearby than directly overhead. This is useful for edge-of-cloud or approaching-field situations.
- If `center_probability` is higher than `mean_probability`, the site is favorable but the surrounding area is less supportive.
- If `spatial_variance` is elevated and `spatial_consistency` is lower, treat the output as more localized or less uniform across the nearby area.
- If `spatial_gradient` or `edge_signal` is large, the strongest signal is nearby rather than centered exactly over the observer.

Current spatial behavior:

- Base radii remain phenomenon-specific, but the effective `radius_km` is adaptive and scales with `cloud_variability` and `wind_shear_250`.
- All phenomena use the same weighted-blend aggregation after distance weighting.
- `crepuscular_rays`, `sun_pillar`, and `lunar_pillar` apply directional weighting toward the active source azimuth.
- `rainbow` and `moonbow` apply directional weighting toward the anti-source direction, where bows are observed.

Sampling weights control how much each point contributes, rather than reducing the underlying weather score. The blend is `0.6 * sum(p * w) / sum(w) + 0.4 * max(p * w / max(w))`, using only finite probabilities with positive weights. A uniform field with probability `p` therefore stays at `p`, including at the default grid spacing. Spatial statistics use raw point probabilities and normalized weights, so distance alone does not create apparent cloud variability.

Before the October 24, 2026 correction, weighted contributions were divided by the number of grid points. Even perfect conditions then scored at most about `0.508` (`0.487` for directional phenomena), making an alert threshold of `0.8` unreachable with the default spatial grid. The corrected aggregation removes that ceiling while retaining distance and directional influence on localized peaks.

Practical guidance:

- For alerts, keep using `peak.probability` or `current.probability` as the main trigger, and use `spatial_context` as supporting evidence.
- For a map or dashboard, `center_probability` is the cleanest "right here" number, while `mean_probability` and `max_probability` show whether the surrounding area is weaker or stronger.
- For brief human-readable summaries, mention when `max_probability` is much higher than `center_probability`; that usually indicates the phenomenon is nearby rather than centered exactly over the observer.

## API Usage

If `fastapi` is not installed, the repo includes a standard-library WSGI server:

```bash
python3 api/server.py
```

Then request:

```bash
curl "http://127.0.0.1:8000/predict?lat=32.8&lon=-96.8&mode=forecast"
```

Optional API query parameters:

- `at_time=2026-04-13T18:00:00Z`
- `illumination=solar`, `illumination=lunar`, or `illumination=solar,lunar`
- `time_window_hours=0,1,2,3`
- `phenomena=halo,fogbow`
- `spatial_resolution_km=10`
- `lightweight=true`
- `debug=true`

If `fastapi` and `uvicorn` are installed, run:

```bash
uvicorn api.server:app --reload
```

## Data Source Behavior

Forecast mode:

- NOAA NOMADS GFS
- newest cycle attempted first
- older cycles used automatically if the newest file is not published yet
- short-horizon timeline slots re-request forecast fields at the target hour when possible
- each time slot is evaluated across an adaptive 3x3 km-based grid before weighted aggregation

Observed mode:

- NOAA GOES cloud-layer products for cirrus and high-cloud conditions
- GOES total cloud fraction (`TCF`) for directional cloud-shadow forecasts, with METAR total-coverage and GFS `TCDC` fallbacks
- NOAA GOES cloud optical depth products when available
- Aviation Weather Center METAR observations for precipitation and cloud layers
- NOAA/NWS station discovery for locating nearby observing stations
- NOAA GFS fallback for upper-air, condensate, and other unavailable observed-mode inputs
- Observed timelines update celestial geometry at each slot and can advect recent cloud observations for the first hour.

Fallback behavior:

- If GOES cloud optical depth is unavailable, the predictor falls back to a hybrid optical-thickness proxy built from GFS condensate support and `humidity_250`.
- If both GOES optical depth and GFS condensate support are unavailable, cloud optical thickness falls back to `cirrus_coverage * 0.5`.
- Observed timelines use persistence for weather fields without time-matched advection inputs.
- If the latest GFS cycle is unavailable, forecast mode falls back to older cycles quietly before failing.
- Confidence now combines explicit data, feature, spatial, and temporal components, with source quality folded into the data term.
- Lunar mode uses the same weather field but switches the active geometry and visibility source to the Moon, including moon-phase and sky-darkness scaling.

## Model Summary

The implementation uses quantitative rule-based models in `optics_models/`. The [October 24 model reasonableness review](docs/model-reasonableness-review-2026-10-24.md) documents physical constraints, missing-data handling, and remaining calibration limits.

Each probability is built from three smooth components:

- `PhysicalCondition`
- `Visibility`
- `Geometry`

The models use a weighted log-product combination step, normalized so full component support maps to `1.0` while missing or weak components remain strongly suppressive. These are heuristic suitability scores, not probabilities fitted to labeled observations. A score of `0.8` should not be interpreted as a measured 80% occurrence rate; `confidence` describes input support and consistency rather than verified forecast accuracy.

Shared implementation details:

- `temp_250` is the 250 mb temperature in Celsius.
- `humidity_250` is normalized to a 0-1 fraction.
- `cirrus_coverage` is sourced from GOES/GFS high cloud coverage and normalized to 0-1.
- `cloud_optical_depth` preserves raw GOES COD. `cloud_optical_thickness` retains its legacy normalized representation. GFS condensate/RH-derived optical-depth values are heuristic proxies, not measured column COD.
- `mu = max(0.05, sin(source_elevation))` (degrees converted to radians); `thin_cirrus = cirrus_coverage * (tau/mu) * exp(1 - tau/mu)`.
- `ice_phase` is explicit phase evidence, condensate ice fraction, or a temperature prior (0 C to -38 C); missing phase uses a weak 0.5 prior with high-cloud evidence. A zero model ice amount is not missing. `ice_presence` is retained as a compatibility alias for phase.
- `source_gap = (1 - low_cloud_cover) * (1 - mid_cloud_cover)` for known layers, with a conservative total-minus-high fallback when lower layers are missing. `source_transmission = exp(-tau/mu)`.
- Ice displays use source gap and brightness but not a second cirrus optical-depth penalty; other updated models use gap and slant-path transmission.
- `plate_alignment` and `column_alignment` use a dry bulk Richardson-number proxy when 200/300 mb wind and temperature are available. Horizontal wind spread is retained as `wind_spread_250` (`wind_shear_250` legacy alias); it is not vertical shear.
- `cloud_variability` comes from total-cloud neighborhoods when available; missing variability is NaN, not an optimal corona input.
- `source_visible` is the horizon sigmoid. Lunar brightness combines phase-angle illuminance, optical airmass, and sky darkness. The lunar geometry includes orbital perturbations, topocentric parallax, and standard refraction.
- Forecast rain uses instantaneous GFS PRATE converted from kg m^-2 s^-1 to mm/h. Instantaneous CRAIN screens known non-rain cases. METAR intensity and vicinity codes provide a rain-rate proxy.
- Rainbows, secondary rainbows and moonbows use known 2–20 km antisource-sector precipitation with observer illumination. When the sector is unavailable, center rain is an explicitly lower-information fallback; `antisolar_rain_samples` identifies the directional evidence.
- `surface_visibility` (statute miles) and `fog_presence` are populated from METAR parsing.
- `score_type` is `uncalibrated_suitability`; `confidence_type` is `input_quality`. `current.input_quality` aliases legacy `confidence`. Existing probability fields remain for compatibility.
- Predictor output also includes:
  `confidence`, a weighted blend of the explicit `confidence_components`
  `timeline`, a 0-3 hour forecast window with `now`, `1h`, `2h`, and `3h`
  nested `peak.probability` and `peak.time`, the strongest horizon slot and its earliest timestamp
  `reason`, a short explanation string derived from the strongest supporting or limiting factors
  optional `debug` terms for `P`, `V`, and `G`

Helper formulas:

```text
sigmoid(x; k, x0) = 1 / (1 + exp(-k * (x - x0)))
gaussian(x; mu, sigma) = exp(-((x - mu)^2) / (2 * sigma^2))

combine_log(P, V, G) =
  clamp(exp(
      1.2 * log(clamp(P) + 1e-9)
    + 1.0 * log(clamp(V) + 1e-9)
    + 1.1 * log(clamp(G) + 1e-9)
  ))
# If any clamped component is zero, the result is exactly zero.
```

Where `clamp()` limits a value to the `0..1` interval. With `P = V = G = 1`, the result is `1.0`; a zero required component returns exactly zero. Temporal smoothing preserves zero-support slots, so future favorable conditions cannot create support at a currently impossible time.

### Phenomenon Models

`halo`

```text
P = ice_presence * thin_cirrus
V = source_visible * source_gap * brightness_factor
G = clamp((source_elevation + 1) / 6)  # zero outside [-1, 90]
Probability = combine_log(P, V, G)
```

Rule summary: halos favor thin icy cirrus, visible sun, and a nearly flat daytime solar geometry.

`parhelia`

```text
P = ice_presence * thin_cirrus * plate_alignment
V = source_visible * source_gap * brightness_factor
G = gaussian(source_elevation; 20.0, 15.0) if 0 <= source_elevation < 61 else 0
Probability = combine_log(P, V, G)
```

Parhelia uses plate alignment and source elevation. The geometry term is zero at and above 61 degrees.

`cza`

```text
P = ice_presence * thin_cirrus * plate_alignment
V = source_visible * source_gap * brightness_factor
G = gaussian(solar_elevation; 22.0, 5.0)
Probability = combine_log(P, V, G)
```

Rule summary: same ice-and-thin-cirrus support as halo, but with a much tighter solar-elevation window. Geometry is zero outside `0 <= solar_elevation < 32` degrees.

`circumhorizontal_arc`

```text
P = ice_presence * thin_cirrus * plate_alignment
V = source_visible * source_gap * brightness_factor
G = sigmoid(solar_elevation; 0.6, 58.0)
  * gaussian(solar_elevation; 66.0, 8.0)
Probability = combine_log(P, V, G)
```

Rule summary: the same thin icy cirrus support is required, and geometry is zero unless `58 < source_elevation <= 90` degrees.

`upper_tangent_arc`

```text
P = ice_presence * thin_cirrus * column_alignment
V = source_visible * source_gap * brightness_factor
G = gaussian(source_elevation; 12.0, 7.0)
  * (1 - sigmoid(source_elevation; 0.35, 32.0))
Probability = combine_log(P, V, G)
```

Upper tangent arcs favor low source elevation and thin icy cirrus. The geometry score declines smoothly as the source rises.

`sun_pillar`

```text
P = ice_presence * thin_cirrus * plate_alignment
V = source_visible * source_gap * brightness_factor
G = gaussian(solar_elevation; 2.0, 4.0)
  * (1 - sigmoid(solar_elevation; 0.4, 14.0))
Probability = combine_log(P, V, G)
```

Rule summary: sun pillars emphasize near-horizon geometry and require ice-bearing cloud rather than humidity alone.

`crepuscular_rays`

```text
P = 4 * total_cloud * (1 - total_cloud)
  * gaussian(total_cloud; 0.5, 0.3) * gaussian(cloud_variability; 0.5, 0.3)
  * optional surface-visibility scattering proxy
V = source_visible * source_gap * source_transmission * brightness_factor
G = gaussian(solar_elevation; 6.0, 6.0)
Probability = combine_log(P, V, G)
```

Rule summary: crepuscular rays now use explicit cloud-structure variability instead of raw optical thickness in the physical term.

`rainbow`

```text
dry_baseline = sigmoid(0; 5.0, 0.1)
P = (sigmoid(antisolar_rain_rate; 5.0, 0.1) - dry_baseline) / (1 - dry_baseline)
V = source_visible * source_gap * source_transmission * brightness_factor
G = gaussian(solar_elevation; 20.0, 15.0)
Probability = combine_log(P, V, G)
```

Rule summary: dry, negative, or missing precipitation gives zero physical support. Cloud thickness attenuates the light-source visibility term. The primary above-horizon bow model requires `0 <= source_elevation < 42` degrees; the same limits apply to moonbows using lunar elevation. The model assumes a ground-level observer and does not cover below-horizon aircraft or waterfall geometries.

`fogbow`

```text
visibility_support = gaussian(surface_visibility; 0.8, 0.8)
# visibility_support = 1 if visibility is unavailable; reported fog is still required.
P = fog_presence * visibility_support
  * (1 - sigmoid(precipitation; 8.0, 0.6))
V = source_visible * source_gap * source_transmission * brightness_factor
G = gaussian(solar_elevation; 15.0, 12.0)
Probability = combine_log(P, V, G)
```

Rule summary: fog or mist evidence is required; low visibility from smoke or haze alone does not establish droplets. Missing visibility does not prevent a reported fog observation from contributing. Geometry is zero outside `0 <= solar_elevation < 42` degrees.

Practical note: `fogbow` is best supported in `observed` mode because `surface_visibility` and `fog_presence` come from METAR parsing. Without a fog/mist signal, the forecast-mode fogbow score is zero.

Lunar reuse summary:

- `lunar_halo` reuses the halo model with lunar source geometry and brightness scaling
- `paraselenae` reuses the parhelia model with lunar source geometry and brightness scaling
- `lunar_pillar` reuses the sun-pillar model with lunar source geometry and brightness scaling
- `moonbow` reuses the rainbow model with lunar source geometry and brightness scaling
- `lunar_corona` is a lunar-specific thin-cloud diffraction model

`lunar_corona` requires a finite positive cloud optical-thickness input; clear or missing cloud evidence gives zero physical support. Its Gaussian preferences remain heuristic and do not measure particle-size distributions directly.

New solar forecasts:

- `solar_corona` shares the lunar model's diffraction core, uses solar visibility, and requires the Sun above the horizon. The lunar entry point and parameter imports remain supported.
- `secondary_rainbow` shares the primary bow's precipitation and illumination terms but uses its own geometry, including partial-color support between 51 and 54 degrees. Its stronger visibility weight models a fainter bow's greater need for illumination/contrast, without imposing a fixed maximum score below the alert threshold.
- `anticrepuscular_rays` evaluates sunward cloud/gap support separately from antisolar cloud clearance. It uses total cloud coverage, not just high cirrus. Both directional sample sets must be available; `--lightweight` therefore yields zero support for this phenomenon with an explanatory reason.

These three entries include `current.viewing_azimuth` in degrees clockwise from north. Solar corona points toward the Sun; the bow and anticrepuscular rays point toward the opposite sky. Anticrepuscular-ray `spatial_context` also includes `source_cloud_fraction` and `antisolar_cloud_fraction` when available. The scores remain heuristic suitability estimates; particle-size uniformity, full-path scattering, and actual secondary-bow contrast are not measured directly.

Select the new forecasts explicitly:

```bash
python3 cli/command.py --lat 32.847 --lon -96.806 --mode observed \
  --illumination solar --phenomena solar_corona,anticrepuscular_rays,secondary_rainbow
```

## Alert Integration

The sibling alert project can invoke this predictor directly through the `atmospheric_optics` provider.

Example `alerts.toml` target:

```toml
[[sources]]
name = "atmospheric_optics"
provider = "atmospheric_optics"
db_file = "state/atmospheric_optics.db"

[[sources.targets]]
name = "Home"
url = "atmospheric-optics://home"
threshold = 0.8
timeout_seconds = 180
lat = [32.847, 30.46]
lon = [-96.806, -97.80]
site = ["Dallas", "Austin"]
mode = "observed"
illumination = "solar,lunar"
project_dir = "../atmospheric_optics"
phenomena = [
  "halo",
  "parhelia",
  "cza",
  "circumhorizontal_arc",
  "upper_tangent_arc",
  "sun_pillar",
  "crepuscular_rays",
  "rainbow",
  "fogbow",
  "solar_corona",
  "anticrepuscular_rays",
  "secondary_rainbow",
  "lunar_halo",
  "paraselenae",
  "lunar_pillar",
  "lunar_corona",
  "moonbow",
]
```

Notes:

- `threshold` is applied to each phenomenon's `peak.probability`.
- `timeout_seconds` can be raised for observed-mode targets so GOES and METAR ingestion have enough time to complete in cron jobs.
- If `phenomena` is omitted, the alert provider defaults to all supported phenomena.
- `illumination` is optional and defaults to `solar,lunar`; set it to `solar` or `lunar` to run only one illumination set.
- `lat`, `lon`, and `site` can be arrays for multi-location checks; `site` defaults to `NA`.
- Optional target options `at_time` and `time_window_hours` are passed through to the CLI.
- Alert items use the phenomenon object's `peak.probability`, `peak.time`, and `current.reason`.
- Exported JSON preserves the nested per-phenomenon structure, including `spatial_context`, instead of flattening it.

Web export example:

```bash
cd ../alert
python3 -m alert.providers.atmospheric_optics \
  --config alerts.toml \
  --source atmospheric_optics \
  --target-name Home \
  --prediction-only \
  --output ../../web/astro/table/data/atmospheric_optics.json
```

## Tests

Run the full suite:

```bash
pytest -q tests
```

From the repository root, use `python3 -m scripts.controlled_model_comparison` for the synthetic physics comparison and `python3 -m scripts.controlled_threshold_replay` for the synthetic threshold workload. Both commands accept `--help`.

### Regional feeds and cloud geometry

Set `ATMOSPHERIC_OPTICS_REGIONAL_WEATHER=1` to enable CONUS HRRR rain and cloud cover in forecast mode and MRMS rain in observed mode. Both feeds use `wgrib2`. GFS and METAR provide fallback inputs when the regional feeds have missing coverage or unavailable products.

Observed mode screens GOES retrievals by product quality and uses matching scans for phase, cloud-top height, effective particle size, aerosol optical depth, and cloud optical depth. The GOES layers use 0–10,000, 10,000–18,000, and 18,000+ feet above sea level. At the observer, the model projects the source direction to representative lower layer heights and the retrieved cloud top when terrain height is available. With spatial sampling enabled, future observed slots up to one hour can advect recent GOES cloud layers using GFS winds. Fractional-hour slots recalculate the celestial geometry at the requested time. GFS and HRRR weather retain hourly resolution.

### Outcome journal and threshold migration (December 2026)

Enable the local SQLite journal by setting `ATMOSPHERIC_OPTICS_JOURNAL` to a private writable path. New journal entries store the request and its weather snapshots in compressed form, and the prediction returns a `run_id`.

```bash
export ATMOSPHERIC_OPTICS_JOURNAL=/path/to/optics-journal.sqlite
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" label RUN_ID halo seen --look-reason scheduled
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" import-labels reviewed-camera-labels.csv
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" replay RUN_ID
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" report --held-out-from 2026-12-01
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" calibration
python3 -m prediction.verification "$ATMOSPHERIC_OPTICS_JOURNAL" alert-thresholds --descriptive
```

Feedback applies to the current slot. The CSV accepts `run_id,phenomenon,outcome,source,look_reason` with outcomes `seen`, `looked_not_seen`, and `did_not_look`. The report excludes `did_not_look` from labeled metrics. Pass a chronological split to fit calibration on earlier labels and evaluate it on later ones. Replay accepts runs recorded with archived weather snapshots.

The sibling alert provider can consume slot decisions directly and journal each scheduled run. Fixed cutoffs are the default. Learned cutoffs require positive chronological holdout Brier skill versus climatology and enough positive and negative non-alert looks. [December implementation notes](docs/model-improvements-2026-12-10.md)

The threshold pilot provides fixed, hybrid, adaptive, and disabled decision modes with indexed journal history and separate delivery controls. [Threshold policy and usage](docs/threshold-management.md)

# December 10 model improvements — implementation notes

Base commit `40aa442`. The first implementation increment introduced the physics changes and run journal. Revision `physics-2026-12-10-r2` adds the remaining weather inputs, geometry, and verification workflows.

| Recommendation | Implementation |
| --- | --- |
| R0 | SQLite journal and offline replay from saved snapshots. Manual and reviewed camera-label import. Time-filtered chronological evaluation, fitted isotonic mapping, climatology and thin-cloud baselines, and revision-matched peak-cutoff integration with the sibling alert provider. A representative labeled observing season is still needed. |
| R1 | Raw GOES COD and quality-screened CCL layers. NOAA metadata and two GOES files confirm CF1–CF2 cover 0–10,000 ft, CF3 covers 10,000–18,000 ft, and CF4–CF5 cover 18,000 ft and above. Max cover within a band is a lower bound where layer overlap is unknown. METAR or model estimates supply missing layers. |
| R2 | Unimodal slant-depth response with zero support when optical depth is zero. |
| R3 | GOES cloud-top phase is used for upper clouds when a quality-screened height identifies the upper band. Temperature, condensate ice fraction, and cloud genus provide fallback evidence. |
| R4 | Instantaneous PRATE and CRAIN use the same step. GFS also publishes period averages for both fields, which are filtered before CSV extraction. MRMS phase flags distinguish rain from snow and hail. METAR precipitation remains a surface proxy. |
| R5 | Observer illumination and antisource rain use separate samples for primary and secondary rainbows and moonbows. The existing 2–20 km sector and center fallback apply to the regional inputs. |
| R6 | Flat halo geometry above 5 degrees, 61-degree parhelia gate, and shared plate and column alignment. |
| R7 | Dry bulk Richardson number from 300/200 mb winds and temperatures. Horizontal spread has a separate alias. Fine-scale turbulence measurements are needed to validate alignment. |
| R8 | Total-cloud crepuscular rays with optional AOD, effective-size variation for coronae, METAR suspended ice crystals for pillars, directional fog contrast for fogbows, and lunar perturbations, parallax, refraction, and airmass. Fog contrast is limited by station spacing and coverage. |
| R9 | Wind-advection nowcast for recently observed GOES layers up to one hour ahead. GFS winds at 850, 600, and 250 hPa proxy low, mid, and upper layer motion. |
| R10 | Matching-scan GOES phase, height, effective particle size, AOD, and COD with product-specific quality screening. Opt-in CONUS HRRR and phase-screened MRMS. |
| R11 | Input quality and suitability metadata, fractional forecast offsets, spherical source-path sampling with retrieved cloud-top height, and cloud-genus evidence. |

GOES CCL uses good-quality pixels. Additional products use documented product-specific flags. The phase product describes the visible cloud top, and effective-size variation describes spatial changes in retrieved effective size. [NOAA CCL metadata](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ncdc%3AC01573/html) · [GOES product documentation](https://www.ospo.noaa.gov/resources/documents/PUG/GS%20Series%20416-R-PUG-L2%20Plus-0349%20Vol%205%20v3.0%20final.pdf)

## Controlled comparison

The following values were evaluated with the same synthetic normalized inputs in both the base commit and modified working tree. These are **not** historical weather replay or accuracy metrics. Case definitions are adapted from the recommendation document; A/B use a cold temperature prior, G uses COD 0.12, H uses a broken lower layer and small COD. The original combiner's epsilon is unchanged.

| Case | Base | Updated |
| --- | ---: | ---: |
| A halo | 0.0534198 | 0.609781 |
| A parhelia | 0.020894 | 0.207863 |
| B zero ice | 0.236519 | 0 |
| B trace ice | 0.000104101 | 0.609781 |
| C zero COD support | 0.9 | 0 |
| C COD 1 support | 0.626317 | 0.662183 |
| D geometry 20 | 1 | 1 |
| D geometry 45 | 0.457833 | 1 |
| D geometry 60 | 0.135335 | 1 |
| E rainbow COD 1 | 0.816573 | 0.0525929 |
| E rainbow COD 10 | 0.412287 | 9.79053e-10 |
| E rainbow COD 50 | 0.360118 | 9.78857e-10 |
| F low overcast rainbow | 0.574018 | 0 |
| G corona missing | 0.315966 | 0.136947 |
| G corona uniform | 0.0819111 | 0.187382 |
| H crepuscular rays | 0.188498 | 0.412925 |

## Validation and deployment

- The original A–H controlled comparisons are reproducible with `python3 -m scripts.controlled_model_comparison`. They use synthetic weather inputs.
- GFS precipitation fields were checked against the f003 inventory and real public archive GRIB messages. Live checks also sampled the GOES, HRRR, and MRMS products. The NOMADS service rate-limited a later live check. [NOAA GFS f003 inventory](https://www.nco.ncep.noaa.gov/pmb/products/gfs/gfs.t00z.pgrb2.0p25.f003.shtml) · [NOAA HRRR product inventory](https://www.nco.ncep.noaa.gov/pmb/products/hrrr/) · [NOAA MRMS products and phase flags](https://www.nssl.noaa.gov/projects/mrms/operational/tables.php)
- A near-horizon topocentric lunar position was checked against JPL Horizons and is covered by a regression test. The airmass treatment uses a standard clear-air extinction prior. [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/manual.html) · [Schlyter lunar perturbations](https://stjarnhimlen.se/comp/ppcomp.html)
- Offline replay reproduced halo and rainbow scores from a run using archived GOES and METAR observations. Labeled calibration and cutoff export were exercised with controlled test runs. Measured forecast skill, an operational cutoff, fog-edge validation, and fine-scale alignment validation require independent labeled observations. The repository contains weather fixtures but no representative observing-season outcomes.
- The model returns uncalibrated suitability and input quality. The original probability and confidence keys remain compatibility aliases. Keep the opt-in journal private because it contains locations and input weather.

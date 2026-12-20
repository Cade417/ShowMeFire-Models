# Train Missouri station fire-weather guidance

From the training checkout use `.\smf run station_mos`, or run the module directly to choose a fresh destination.

```powershell
& .venv/Scripts/python.exe -m fire_weather_hybrid.train_station_mos `
  --data-root $env:SMF_DATA_ROOT --output data/station-mos/my-candidate
```

The data root must contain stable `archive/forecasts/station_forecasts_YYYYMMDD_HH.json` files, daily Synoptic `archive/raw_data/raw_data_YYYYMMDD.json` and `archive/raw_data/synoptic_station_metadata.json`. The trainer starts April 1, 2026 to avoid early wind convention changes. It selects Missouri RAWS stations, matches the nearest reading within a strict half hour, uses recorded unit conversions including the project's verified Synoptic fuel-stick convention, and applies the API's stuck-sensor and range checks. A station needs at least 100 complete training matches.

The four XGBoost models learn observation minus archived forecast. Input wind already includes the fire wind adjustment. The label uses observed RAWS wind at its assumed 20-foot reference. The project equilibrium moisture estimate, forecast trends, precipitation context, station ID, cycle and lead help identify systematic errors. No valid-time observations enter the predictors.

The project frozen calendar excludes test, pending and purge dates from fitting, selection and calibration. Cycle, validity and observation dates must all have the same eligible role. Within training dates, the newest 18 eligible dates are reserved for forward scoring, the previous 17 for simultaneous error samples and the previous 16 for choosing a correction weight from 0 to 1 for each variable by minimum absolute error. Two calendar days separate successive groups. At least 45 older training dates are required. Quality control and station filtering can reduce represented dates. Only complete matches enter the reported scores.

Review `evaluation.json`, including Elevated misses and dry, windy subsets. Historical receipt timestamps are unavailable. The sample can include both cycles for one station observation. Neither independent event counts nor prospective forecast performance can be inferred from the row count.

The directory includes `bundle.json`, the four native trees, `calibration.npz` and the evaluation report. Training never writes into the API registry. The shared runtime is exported by `fire_weather_hybrid.export_runtime`. Review changes to shared code in both repositories and check the observation QC mirror with `.\smf mirrors check`. See `api/docs/station_mos.md` in the workspace for replay, staff access and the December 2026 results.

## High-danger detection

The detector uses only fit dates to build `detection.npz`. Each row contains the simultaneous observed minus archived errors for fuel moisture, RH and sustained fire wind. Select snow-free or unknown-snow forecasts below both moderate RH and low moisture thresholds and subtract the column medians. There were 5,076 such rows in the December candidate. Fewer than 200 leaves direct review only.

Apply those full vectors to a single forecast hour at a time, then score each scenario through the canonical rule. This is a sensitivity analysis. It preserves dependence within an observed error vector and never combines separate hours' worst values. The baseline remains a distinct input so a correction cannot erase an existing direct signal.

Validation selects the lowest cutoff in 1 percentage point increments above floors of 15% for Elevated and 5% for the two higher tiers. The additional false alarm budgets are 1%, 0.1% and 0.025% of validation negatives without an existing flag at that tier. The search starts at Extreme and carries its flags into lower tiers. These are design choices for a private review queue. They do not constrain false alarms in future weather. The priority subset uses a separate 10% Elevated analog support check for corroboration. Critical and Extreme recall is undefined when no positive examples exist.

## Audit without retraining

Use subsequent archived cycles and matching observations. The audit omits snow-masked cases and missing observations and separates the trained stations from eligible baseline-only stations. Zero scored rows means unavailable evidence. Metadata must establish Missouri RAWS membership. The audit checks replay skill and cannot certify historical issuance times.

```powershell
& .venv/Scripts/python.exe -m fire_weather_hybrid.audit_station_detection `
  --bundle data/station-mos/mo-20261217-v2 --start 2026-11-30 --end 2026-12-17 `
  --output data/station-mos/my-audit.json
```

The optional `--legacy` mode is restricted to dates before March 27, 2026. It omits station corrections and compares the archived wind against a sensitivity run with the later 0.8 adjustment. Keep those results separate from modern forecast verification. Synthetic boundary checks in each report are deterministic software checks and never contribute to observed event counts.

## NEXGEN-FIREWX V3 historical training

The spring archive for 2015–2026 contains 138,056 joined forecast and station rows across 610 cycles. The historical input table has raw HRRR temperature, relative humidity and wind, a timestamped prior 10-hour stick measurement where available, and target-hour observations for verification. Five deliberately selected severe-weather days supplement the seven years of cached HRRR.

Run these commands from the training checkout.

```powershell
& .venv/Scripts/python.exe -m scripts.fetch_targeted_rain --root data/station-mos/spring-2015-2026 --grid-reference data/station-mos/missouri-spring/TMP-hrrr.t12z.wrfsfcf07.grib2
& .venv/Scripts/python.exe -m scripts.reconstruct_spring_moisture --root data/station-mos/spring-2015-2026
& .venv/Scripts/python.exe -m fire_weather_hybrid.train_station_v3 --historical data/station-mos/spring-2015-2026/reconstructed-fuel-moisture.parquet --previous data/station-mos/mo-20261217-v2 --output data/station-mos/my-v3-candidate
```

Reconstruction uses the 10-hour equilibrium relaxation model with cumulative HRRR precipitation wetting. The first available forecast lead approximates the preceding forecast hours, using the initial observed weather when available. Missing initial moisture uses an equilibrium estimate. Rain intervals of unknown amount remain flagged. This experimental reconstruction approximates 10-hour fuels without exact historical snow, radiation or archived Show Me Fire fuel-moisture forecasts. The forecast state does not ingest target-time observations. The model fits residuals against those observations only on training dates.

V3 reserves the existing frozen calendar, independent validation and calibration weeks, and all of March 14, 2025 as a separate known challenge case. The historical moisture and weather models use the forecast-only reconstruction inputs. The V3 review classifier uses historical fit rows alongside the modern archive's fit rows. Its historical analog bank uses full simultaneous forecast errors from calibration dates. Thresholds were selected on validation, with a fixed 2% analog stress threshold for Extreme because no training or validation Extreme events were available.

NEXGEN-FIREWX V3 retains the same four modern weather models and calibration sample as V2. The additional risk classifier and historical analogs generate review tiers. The historical predictor can be used on reconstructed raw-HRRR station frames using `StationMOS.predict_historical`. To replay the frozen and March challenge rows:

```powershell
& .venv/Scripts/python.exe -m fire_weather_hybrid.replay_station_v3 --historical data/station-mos/spring-2015-2026/reconstructed-fuel-moisture.parquet --candidate data/station-mos/my-v3-candidate --previous data/station-mos/mo-20261217-v2 --output data/station-mos/my-v3-candidate/replays
```

### December 20, 2026 V3 candidate

The refined candidate at `data/station-mos/mo-20261220-v3-refined` reduced historical frozen fuel moisture MAE from 5.27 to 2.20 percentage points against the physical reconstruction. It also improved historical temperature and RH errors against the V2 transfer comparison, while the historical wind error rose from 0.93 to 1.01 m/s. The modern V2 weather assets are identical.

| Review tier and evaluation | V2 hits | V3 hits | V2 false alarms | V3 false alarms |
|---|---:|---:|---:|---:|
| Historical frozen Elevated+ (903) | 367 | 696 | 668 | 2337 |
| Historical frozen Critical+ (37) | 23 | 31 | 264 | 472 |
| March challenge Critical+ (10) | 4 | 6 | 34 | 47 |
| March challenge Extreme (2) | 0 | 0 | 0 | 3 |
| Modern forward Elevated+ (18) | 15 | 13 | 68 | 31 |
| Modern frozen Elevated+ (30) | 25 | 22 | 226 | 126 |

Historical review is a replay using reconstructed forecasts and a V2 transfer comparison. The frozen archive contains 37 Critical-or-higher cases but no Extreme cases. Both March Extreme observations were flagged at lower review tiers. These counts support staff evaluation, and independent prospective severe events remain necessary to establish operational performance.

## Release lifecycle

Alpha candidates are the individual research bundle directories created by `train_station_v3`. Register a complete, evaluated candidate into the existing `nexgen_firewx` beta registry:

```powershell
& .venv/Scripts/python.exe -m fire_weather_hybrid.register_nexgen_beta --candidate data/station-mos/mo-20261220-v3-refined
& .venv/Scripts/python.exe -m smf release nexgen_firewx --dry-run
```

The registry version identifies the release, and the bundle's model version identifies the V3 architecture. The beta contains the native model assets, calibration/error banks, checksums and evaluation report. Registry identity is derived from asset checksums. The normal release command publishes a GitHub prerelease for import on the API's Model Admin page.

For subsequent training runs through `smf run nexgen_firewx`, set `SMF_NEXGEN_HISTORY` to the reconstructed historical parquet, `SMF_NEXGEN_PREVIOUS` to the prior modern station bundle, and `SMF_NEXGEN_CANDIDATE` to a new output directory. The training step fits and evaluates the candidate before registering it as beta. Production corresponds to the registry's stable channel and requires prospective severe-event and statewide spatial evaluation before promotion.

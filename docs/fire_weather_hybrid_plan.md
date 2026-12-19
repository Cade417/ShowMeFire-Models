# Missouri fire-weather hybrid implementation plan

This family is a private staff research product. Its target is conditional
surface-fire potential if ignition occurs. Official warning issuance and fire
occurrence are different targets and are not used as interchangeable labels.

## Components, rationale and contracts

| Component | Why use it | Inputs | Outputs |
|---|---|---|---|
| Existing NOAA acquisition framework | Reuse native GRIB parsing, caching and precipitation semantics | HRRR short/extended runs, RRFS, GEFS | Normalized native hourly weather, source cycle/receipt provenance |
| WeatherNext reader | Add approved Google guidance without changing the API's Zarr-v2 dependencies | Application Default Credentials, project, approved statistics/raw store, cycle | Cropped hourly NetCDF with explicit units, actual time axes and checksums |
| Native-source landscape aggregation | Local terrain and fuel variability affect wind exposure and spread | USGS DEM, LANDFIRE FBFM40, canopy cover/height, Missouri/CWA boundaries | Fixed 1 km terrain, fuel categories/fractions, burnable fraction and office grid |
| Weather XGBoost regressors | Tabular nonlinear station bias varies with lead, season and landscape | Causal NWP, station residual labels with explicit units and wind height | Bounded temperature, RH and speed corrections; dewpoint/vector magnitude consistency |
| Official NFDRS4 dead-fuel engine | Fuel moisture needs state and precipitation history, especially for long lags | Persisted four-class states; hourly temperature, RH, solar, rain; localized 10-h measurements | 1/10/100/1000-h moisture percent, immutable checkpoints and convergence flags |
| Optional fuel XGBoost residuals | Correct a physical forecast only where credible measured labels exist | Physical states, weather/landscape and measured percent moisture | Four independently optional fuel corrections; missing labels defer tasks |
| Two behavior XGBoost regressors | Strong tabular baseline for nonlinear pointwise surface-fire behavior | Corrected weather/fuels, terrain, fuel type, time/lead and optional RAP HDW/Haines | Potential spread m/min and intensity kW/m; consistent derived flame length |
| Residual U-Net | Evaluate whether spatial neighborhoods improve the pointwise baseline | Native-weather/landscape patches and OOF tree behavior | Two bounded log1p behavior corrections; CPU ONNX export with parity check |
| Office screen and optional classifier | Respect differing office criteria without claiming to issue warnings | Coincident RH, explicit 20-ft wind, 10-h fuels; DVN GFDI; verified labeled event classes | Numerical qualifying mask; classifier probability only when both event classes exist |
| Frozen severity reference | Keep tier meaning stable across retraining | Physical spread/intensity reference and optional area/time weights | Low/Moderate/Elevated/Critical/Extreme; no required 0–100 score |

RH and temperature corrections share a derived dewpoint. Wind speed changes
scale the existing earth-relative components. The open-wind 10-m to 20-ft
conversion is explicit; site heights and roughness still require auditing.
Current source blend weights are configured, not claimed learned or optimized.
GEFS members get one source vote in the mean blend. Statistics-feed WeatherNext
means do not create ensemble members or calibrated trajectory probabilities.

## Grid and time

The fixed EPSG:32615 grid is 801 × 792 cells at 1,000 m. It subdivides the
existing forecast extent. Continuous weather uses bilinear reprojection,
precipitation/fractions use area-overlap averaging, and categorical fields use
nearest-neighbor treatment. Fine terrain gradients are calculated before area
aggregation. LANDFIRE CH is converted from meters × 10, overriding the erroneous
unit label in the legacy capture manifest. A 1 km output does not create 1 km
information from coarse guidance.

Day 1 covers a complete America/Chicago local day. Day 2 uses the same contract,
including 23/25-hour DST days. Past analyses and forecast steps are labeled
separately; point queries resolve stable grid cells. Forecast fuel trajectories
are never saved as observed states for the next run.

## Training, evidence and release gates

1. Prepare checked panels, preserving actual unit/height/receipt provenance.
   The migrated archive is diagnostic: some source receipts were not recorded,
   metric and English records coexist, and some unit metadata was dropped.
   Ambiguous temperature/wind values and fuel `gm` values are excluded as labels.
2. Split five-day episodes chronologically with 48-hour purges. Nested OOF
   correction predictions feed behavior fitting. Corrections and runtime run
   in the order weather → fuel → behavior → spatial.
3. Build native-weather sparse-reference patches with outer-fold stacks.
   Reserve later hours for spatial validation with a 48-hour purge, stop after
   five epochs without improvement, and retain the best checkpoint. Report
   tree-only versus hybrid loss rather than assuming the U-Net improves skill.
4. Reserve calibration/test partitions. Fit isotonic classifier calibration
   only with sufficient labels of each class. Save lead-binned empirical
   absolute-error radii; these are marginal station errors, not joint trajectory
   intervals or prospective coverage guarantees.
5. Export checked native JSON models, CPU ONNX, provenance/evaluation JSON,
   risk scale, OOF predictions and SHA256-bound bundle assets. Retraining uses
   `--panel` for newly checked data and `--risk-scale` to retain tier meaning.
6. Before operational release: verify corrected weather beats the raw baseline,
   collect positive warning-condition labels and credible fuel-percent labels,
   condition long-lag states, evaluate geographic holdouts and independent fire
   behavior, and collect at least 30 days of prospective shadow verification.
   Broader statewide area/time risk-reference sampling remains necessary.

Initial engineering includes the acquisition/staging path, native fuel binding,
landscape builder, trainer, private worker/API/viewer, formats/maps, logging and
verification entrypoints. This does not mark the scientific release gates passed.
The local candidate remains experimental and public_eligible=false.

## Primary references

- [WeatherNext GCS access and schemas](https://developers.google.com/weathernext/guides/gcs)
- [Official NFDRS4 source](https://github.com/firelab/NFDRS4), pinned to `84223b95fd395a62ea344257f80a9949cee71e6e`; preserve upstream source licenses.
- [LANDFIRE 2024 canopy height dictionary](https://landfire.gov/sites/default/files/DataDictionary/2024/LF24_CHADD.pdf)
- [Synoptic time-series units](https://docs.synopticdata.com/services/time-series)
- [Missouri fire-weather AOP](https://www.weather.gov/media/sgf/fire/aop.pdf)
- [DVN headline criteria](https://www.weather.gov/dvn/headlines)

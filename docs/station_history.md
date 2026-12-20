# Finding more Missouri fire-weather observations

The training checkout already has a [Synoptic time-series](https://docs.synopticdata.com/services/time-series) downloader. It uses the configured training account. Keep historical work separate from live archives. Check account quotas before requesting multiple seasons.

From the training checkout, this reproduces the seven UTC days around the March 14, 2025 event.

```powershell
& .venv/Scripts/python.exe -m scripts.backfill_synoptic `
  --states MO --networks 2 --start 2025-03-12 --end 2025-03-18 `
  --workers 1 --archive-dir data/station-mos/missouri-spring/archive/raw_data
```

Change the date range and destination to collect another period. Use `--dry-run` to check how many requests are needed. A separate destination is important when replacing days with missing units. The normal resume logic treats structurally valid files as complete, even when unit metadata is missing. Do not assume historical wind units from the numerical values. Some backfills used metric units and other captures used knots.

## March 2025 sample

The local folder `data/station-mos/missouri-spring` contains seven daily responses, their download manifest, three summary CSVs and a NOAA forecast comparison. The network request returned 21 stations before the training exclusion list. After exclusions, station QC, the project's unit normalization and daily UTC sensor checks, 18 stations supplied 2,971 complete observations. The counts cover all hours. Each record uses one station timestamp, with 10-hour stick moisture, RH and sustained wind through the Show Me Fire rule. No seasonal or snow adjustment was applied. These are weather observations, not fire incidents or official warnings.

* `observations.csv` contains complete observations with UTC and Central timestamps.
* `daily-counts.csv` groups mutually exclusive categories by UTC date.
* `critical-extreme.csv` contains 23 Critical and two Extreme records. Both Extreme observations were from Camdenton on the same afternoon.
* `camdenton-forecast-comparison.csv` compares these two observations to the nearest [NOAA HRRR](https://registry.opendata.aws/noaa-hrrr-pds/) grid point, 1.35 km away. The forecasts used the March 14 12Z cycle and leads 7 and 8. Each observation was 13 minutes after the valid time. The estimated fire wind column applies the project's 0.8 factor to 10 m wind speed. The adjacent GRIB2 files contain the four original NOAA fields per lead. These comparisons are derived from NOAA data.

## Expanding the archive

First inventory the HRRR cache and match dates to observations. Prioritize February–April periods with both windy, dry days and quieter days so false alarms can be measured. For years without saved Show Me Fire forecasts, reconstruct the weather and moisture inputs using only data available before forecast issuance. Keep historical reconstructions separate from forecasts actually issued. Do not substitute observed target-hour fuel moisture for a forecast. Reserve complete weather episodes for testing.

## Missouri spring archive, 2015–2026

On December 20, 2026, historical API probes succeeded as far back as March 2015. Synoptic's published limit is 100,000 station-hours per time-series request, and its default concurrency is one. The Missouri network metadata returned 29 stations, giving a maximum of 21,576 station-hours for a 31-day request. No remaining account-specific allowance appeared in the response headers. The exact contract quota is available from Synoptic account administration or support.

The archive at `data/station-mos/spring-2015-2026` uses 36 monthly requests covering February through April each year. It includes stations with historical records even if they are currently inactive, requests fuel moisture explicitly in percent, and uses Synoptic QC with flagged data removed. It also applies the project's daily observation QC and excludes MBGM7. Unit validation occurs before processing. See [Synoptic limits](https://docs.synopticdata.com/services/api-performance-and-limits).

The 36 responses contained 513,485 raw records. After deduplication, the station exclusion and unit-normalized quality control, the archive contains 488,280 observations from 22 stations. Of these, 422,902 have complete inputs for the numerical danger rule. There are 8,906 Elevated, 272 Critical and two Extreme observations. Critical or higher occurred on 68 distinct UTC dates. The two Extreme observations occurred on one day.

The initial continuous historical pairing processed 606 cached HRRR cycles and matched 605 of them to observations, giving 136,844 station-hour pairs. These include 117,035 complete numerical danger labels, 3,827 Elevated and 101 Critical observations. Initial moisture was available for 122,902 pairs. The forecast grid distance and observation timestamp are preserved in each row.

```powershell
& .venv/Scripts/python.exe -m scripts.build_spring_history --root data/station-mos/spring-2015-2026 --stage download
& .venv/Scripts/python.exe -m scripts.build_spring_history --root data/station-mos/spring-2015-2026 --stage build
```

The download resumes from completed monthly source files and stops on request errors. An optional `--request-limit` bounds the number of new months. The build reads the existing HRRR cache and writes paired observations and weather forecasts. The observed category uses the project's canonical thresholds, 10-hour stick moisture, RH and sustained wind. The underlying measurements come from Synoptic Data PBC. Historical station wind height follows the network's 20-foot convention. Station relocation histories have not been audited.

* `source/` holds the preserved monthly station data and measurement units.
* `download-manifest.json` contains the recorded API inventory, completed months and record counts.
* `observations.parquet` includes observed temperature in Celsius, RH in percent, wind in m/s and fuel moisture in percent. Missing danger labels use category -1. Time is UTC.
* `observation-counts.csv` and `critical-extreme.csv` inventory observations by year and severe-weather records.
* `hrrr-station-pairs.parquet` pairs cached 12Z forecast leads 4–15 with nearby observations within 30 minutes. Initial observed moisture is sampled at or before the cycle, up to three hours old. Forecast wind is included at 10 m and with the existing 0.8 fire-wind adjustment. The paired table has observed target-time moisture, not a reconstructed forecast moisture value.
* `targeted-hrrr-pairs.parquet` supplements the cache for 2021–2025 using full 12Z forecast windows on selected severe-event days. These days were selected using observed categories and should be treated as diagnostic cases. NOAA byte ranges and message hashes are retained for audit.
* `historical-station-pairs.parquet` combines both sources on common columns. The `selection` column identifies the available-cache and severe-event-day samples, and `historical-match-counts.csv` gives counts by year and selection.

The combined table has 138,056 station-cycle-lead rows from 610 cycles spanning every year, including 118,082 complete danger labels. It contains 4,054 Elevated, 144 Critical and two Extreme labels with paired HRRR forecasts. Ten cached cycles have fewer than 12 matched leads because of missing observations. The five selected event windows each have all 12 forecast leads. The complete forecast observations include 123,994 timely initial moisture values. The selected cases are useful for examining misses, while event selection prevents treating their pooled frequencies as a representative seasonal test.

The cached HRRR years are 2015–2020 and 2026. The targeted public NOAA download is resumable, with each hour saved independently.

```powershell
& .venv/Scripts/python.exe -m scripts.fetch_spring_cases --root data/station-mos/spring-2015-2026 --dates 2021-03-29 2022-04-06 2023-03-31 2024-04-07 2025-03-14
```

Use `--grid-reference` with a locally available HRRR surface GRIB message to precompute station indices. The decoder verifies the grid section hash for each forecast field before reusing them.

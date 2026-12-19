# Data: who collects it, where it lives, how you know it is current

**The server owns collection.** It captures HRRR, RTMA, RRFS and ensemble members, and (once the capture job is deployed) GEFS, NBM and MRMS,
then bundles each night's files into R2. This computer never collects on a schedule. It downloads bundles with the Data Manager
(`F:\SMF_Data`), unpacks them with `smf data pull day_restore`, and trains from `SMF_DATA_ROOT` (D: drive).

Server side: `api/docs/data_capture.md`. Capture-only models are kept for future training; nothing reads them yet.

## Is it up to date?

`smf status` and the dashboard's Data health page read the **files themselves** (names and sizes), not a downloader's own record.
Each scan also writes `<data root>/ledger.json`: per dataset, which days have how many files. The ledger is the single record
training reads.

## The training gate

Before the data, build or train stage of `fuel_moisture` or `ensemble_fire_danger` runs, `pipeline/gate.py` rescans and checks:

| Finding | Result |
|---|---|
| a needed dataset is missing or empty | **blocks** the run |
| a needed dataset's newest day is over 14 days old | **blocks** the run |
| a 3+ day hole in the last 30 days | warning |
| HRRR files training ignores (reference grids, 09z runs) | warning |
| downloaded bundles not unpacked yet | warning |

On a pass it prints the date range and day count of every input. Override with `--skip-gate` or `SMF_SKIP_GATE=1` (printed, never silent).
Other families are not gated yet; add their datasets to `REQUIRES` in `pipeline/gate.py`.

## Storage format for keeping data long-term

Cached weather files are uncompressed float32. `core/smf_storage.py` writes ordinary NetCDF packed as int16 with a per-variable step
(`core/storage_precision.json`, max error half a step) plus zlib, and checks every file after writing.
`python scripts/pack_cache.py --source hrrr --limit 20` is a dry run that reports the saving (measured 2.6x to 5.4x). `--out <folder>`
writes verified copies. It never deletes or changes the originals.

## Known data problems

- HRRR files for 2026-11-08 and 2026-11-16 carry a stray `dtype` attribute on `step`, so xarray cannot open them.
- The 2026-09-23 to 2026-10-10 hole (RTMA, ensemble, forecasts) predates the nightly bundles.

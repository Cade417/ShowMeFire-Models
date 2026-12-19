"""Measure (and optionally write) the packed ShowMeFire archive format for cached weather files.

Default is a DRY RUN: every file is packed into a temp folder, verified, measured, and the temp copy is thrown away.
Nothing under the data root is written or deleted.

    python scripts/pack_cache.py --source rtma --limit 20
    python scripts/pack_cache.py --source hrrr --limit 10 --out D:/SMF_Data/packed       # writes verified copies there

With --out, packed copies are written to that folder (same layout: <out>/<source>/<file>). ORIGINALS ARE NEVER DELETED OR
CHANGED by this script; remove them yourself once you have checked the copies."""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import paths                                                      # noqa: E402
from core import smf_storage                                      # noqa: E402

SOURCES = {"hrrr": "CACHE_HRRR_DIR", "rtma": "CACHE_RTMA_DIR", "rrfs": "CACHE_DIR"}


def source_files(source, limit):
    if source == "hrrr":
        from core.hrrr_files import training_files
        files = list(training_files(paths.CACHE_HRRR_DIR)[0].values())
    elif source == "rrfs":
        files = sorted((paths.CACHE_DIR / "RRFS").glob("*.nc")) + sorted((paths.CACHE_DIR / "rrfs").glob("*.nc"))
    else:
        files = sorted(getattr(paths, SOURCES[source]).glob("*.nc"))
    files = [Path(f) for f in files]
    return files[-limit:] if limit else files


def pack_one(path, out_path, precision):
    import xarray as xr
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    info = smf_storage.write_archive(ds, out_path, precision)
    problems = smf_storage.verify_roundtrip(ds, out_path, precision)
    return info, problems


def run(source, limit, out_dir=None, say=print):
    precision = smf_storage.load_precision()
    files = source_files(source, limit)
    if not files:
        say(f"No {source} files found under {paths.DATA_ROOT}.")
        return {"files": 0, "before": 0, "after": 0, "problems": 0}
    before = after = bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for path in files:
            target = (Path(out_dir) / source / path.name) if out_dir else Path(tmp) / path.name
            try:
                info, problems = pack_one(path, target, precision)
            except Exception as error:                       # an unreadable source file is reported, never fatal
                bad += 1
                say(f"  UNREADABLE {path.name}: {str(error)[:120]}")
                Path(target).unlink(missing_ok=True)
                continue
            before += path.stat().st_size
            after += info["bytes"]
            if problems:
                bad += 1
                say(f"  PROBLEM {path.name}: {'; '.join(problems)}")
                if out_dir:
                    target.unlink(missing_ok=True)               # never leave an unverified copy behind
    done = len(files) - bad
    saved = 100 * (1 - after / before) if before else 0.0
    say(f"{source}: {len(files)} files, {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB ({before / max(after, 1):.1f}x smaller, {saved:.0f}% saved), "
        f"{bad} failed verification")
    if out_dir:
        say(f"Verified copies are in {Path(out_dir) / source}. Originals were left untouched.")
    else:
        say("Dry run: nothing was written. Add --out <folder> to keep the verified copies.")
    return {"files": len(files), "before": before, "after": after, "problems": bad}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", choices=sorted(SOURCES), required=True)
    parser.add_argument("--limit", type=int, default=20, help="newest N files (0 = all)")
    parser.add_argument("--out", default=None, help="write verified packed copies here (default: dry run)")
    args = parser.parse_args(argv)
    result = run(args.source, args.limit, args.out)
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())

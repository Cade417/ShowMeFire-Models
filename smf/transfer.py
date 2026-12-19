"""Pull selected archives directly to the training workstation and restore them."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, timedelta
import json
import os
import re
import shutil
import subprocess
import sys

import paths
from pipeline import day_restore
from pipelines.unpack_archive_zip import unpack_zip
from scripts.migration.r2_client import r2_bucket, r2_client, r2_credentials_present
from scripts.migration.server_pull import _find_bash

LABELS = {"r2": "R2 day archives", "server": "Server archive ZIPs"}
LOCKS = {"r2": "data:day_restore", "server": "data:archives"}
BLOCK_SIZE = 4 * 1024 * 1024


def partial_path(target, sha):
    return target.with_suffix(f".{sha}.part")


def available_sources():
    if os.getenv("SMF_RUNNER_REMOTE") != "1" or os.getenv("SMF_RUNNER_TRANSFERS") != "1":
        return []
    sources = []
    if r2_credentials_present():
        sources.append("r2")
    if os.getenv("SMF_SSH_TARGET") and os.getenv("SMF_REMOTE_ARCHIVE_DIR"):
        sources.append("server")
    return sources


def selection(source, start, end, components):
    if source not in LABELS or not all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) for value in (start, end)):
        raise ValueError("Invalid transfer source or dates")
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    duration = (last - first).days
    if not 0 <= duration < 31:
        raise ValueError("Choose an ordered range of up to 31 days")
    names = components.split(",") if components else []
    if source == "r2":
        if not names or len(set(names)) != len(names) or set(names) - day_restore.COMPONENT_PREFIXES.keys():
            raise ValueError("Invalid R2 components")
    elif names:
        raise ValueError("Server archives are transferred as whole ZIP files")
    return [(first + timedelta(days=offset)).isoformat() for offset in range(duration + 1)], names


def read_manifest(s3, bucket, prefix, day):
    from botocore.exceptions import ClientError

    try:
        response = s3.get_object(Bucket=bucket, Key=f"{prefix}/{day}/manifest.json")
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
            raise
        return None
    with closing(response["Body"]) as body:
        manifest = json.load(body)
    if manifest.get("day") != day:
        raise ValueError(f"{day}: unexpected manifest date")
    return manifest


def download_part(s3, bucket, part, target):
    size, sha = part["size"], part["sha256"]
    if target.is_file() and target.stat().st_size == size and day_restore.sha256(target) == sha:
        print(f"Verified existing {target.parent.name}/{target.name} ({size:,} bytes)")
        return
    # The checksum names the partial file so a changed manifest never resumes old bytes.
    partial = partial_path(target, sha)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        partial.unlink()
        offset = 0
    if offset < size:
        request = {"Bucket": bucket, "Key": part["key"]}
        if offset:
            request["Range"] = f"bytes={offset}-"
        response = s3.get_object(**request)
        with closing(response["Body"]) as body:
            if offset and response.get("ContentRange") != f"bytes {offset}-{size - 1}/{size}":
                raise RuntimeError(f"{target.name}: unexpected resume range")
            with partial.open("ab" if offset else "wb") as stream:
                reported = offset
                for block in iter(lambda: body.read(BLOCK_SIZE), b""):
                    stream.write(block)
                    offset += len(block)
                    if offset - reported >= 64 * 1024 * 1024:
                        print(f"Downloading {target.parent.name}/{target.name} · {offset:,} / {size:,} bytes")
                        reported = offset
    if partial.stat().st_size != size:
        raise RuntimeError(f"{target.name}: incomplete download")
    if day_restore.sha256(partial) != sha:
        partial.unlink()
        raise RuntimeError(f"{target.name}: ZIP checksum mismatch")
    partial.replace(target)
    print(f"Downloaded and verified {target.parent.name}/{target.name} ({size:,} bytes)")


def pull_r2(days, components):
    s3 = r2_client()
    bucket = r2_bucket()
    prefix = os.getenv("SMF_DAY_ARCHIVE_PREFIX", "day-archive").strip("/")
    root = day_restore.DAY_ARCHIVE_DIR
    manifests, objects, missing = {}, [], []
    for day in days:
        manifest = read_manifest(s3, bucket, prefix, day)
        for name in components:
            key = f"{prefix}/{day}/{name}.zip"
            part = (manifest or {}).get("components", {}).get(name, {})
            if part.get("status") != "present":
                missing.append(f"{day} {name}")
                continue
            if (part.get("key") != key or not re.fullmatch(r"[a-f0-9]{64}", part.get("sha256") or "")
                    or not isinstance(part.get("size"), int) or part["size"] <= 0):
                raise ValueError(f"{day} {name}: invalid ZIP metadata")
            manifests[day] = manifest
            objects.append((part, root / day / f"{name}.zip"))
    for item in missing:
        print(f"Unavailable in R2: {item}")
    if not objects:
        raise RuntimeError("No matching training archives found in R2")
    restore_bytes = sum(member["size"] for part, _ in objects for member in part["members"]
                        if not (paths.DATA_ROOT / member["name"]).is_file())
    download_bytes = 0
    needed = []
    for part, target in objects:
        if target.is_file() and target.stat().st_size == part["size"] and day_restore.sha256(target) == part["sha256"]:
            print(f"Verified existing {target.parent.name}/{target.name} ({part['size']:,} bytes)")
            continue
        partial = partial_path(target, part["sha256"])
        size = partial.stat().st_size if partial.is_file() else 0
        download_bytes += part["size"] - size if size <= part["size"] else part["size"]
        needed.append((part, target))
    if shutil.disk_usage(paths.DATA_ROOT).free < download_bytes + restore_bytes:
        raise RuntimeError("Insufficient disk space for downloads and restored files")
    print(f"{len(needed)} of {len(objects)} ZIPs need transfer · {download_bytes:,} bytes remaining")
    for _, target in needed:
        target.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in [pool.submit(download_part, s3, bucket, part, target) for part, target in needed]:
            future.result()

    record = day_restore.read_manifest()
    restored = record.setdefault("restored", {})
    failures = False
    try:
        for day, manifest in manifests.items():
            folder = root / day
            temp = folder / "manifest.json.tmp"
            temp.write_text(json.dumps(manifest), encoding="utf-8")
            temp.replace(folder / "manifest.json")
            print(f"Restoring {day}")
            counts = day_restore.restore_day(folder, components, paths.DATA_ROOT, False, restored, verify_existing=True)
            print(f"{day}: {counts['copied']} restored, {counts['already_present']} already present, "
                  f"{counts['differs']} conflicting, {counts['refused_oversized']} oversized, "
                  f"{counts['mismatched']} checksum failures, {counts['missing_zip']} missing ZIPs, "
                  f"{counts['skipped_unlisted']} skipped members")
            failures |= any(counts[key] for key in
                            ("differs", "refused_oversized", "mismatched", "missing_zip", "skipped_unlisted"))
    finally:
        day_restore.write_manifest(record)
    return int(failures or bool(missing))


def pull_server(days):
    if not os.getenv("SMF_SSH_TARGET") or not os.getenv("SMF_REMOTE_ARCHIVE_DIR"):
        raise ValueError("The server archive location is not configured")
    names = [f"{day.replace('-', '')}.zip" for day in days]
    env = {**os.environ, "SMF_DATA_ROOT": paths.DATA_ROOT.as_posix(),
           "SMF_ARCHIVE_ZIPS": " ".join(names), "SMF_ARCHIVE_TRANSFER_ONLY": "1"}
    result = subprocess.run([_find_bash(), (paths.REPO_ROOT / "scripts/pull_archives.sh").as_posix()],
                            cwd=paths.REPO_ROOT, env=env)
    if result.returncode:
        return result.returncode
    print("Restoring selected server ZIPs (ZIP CRC checked during extraction)")
    failures = False
    for name in names:
        archive = paths.ARCHIVE_ZIPS_DIR / name
        if not archive.is_file():
            print(f"Unavailable from server and local archive: {name}")
            failures = True
            continue
        _, _, unrecognized, oversized = unpack_zip(archive, verify_existing=True)
        failures |= bool(unrecognized or oversized)
    return int(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=LABELS)
    parser.add_argument("start")
    parser.add_argument("end")
    parser.add_argument("--components", default="")
    args = parser.parse_args()
    try:
        days, components = selection(args.source, args.start, args.end, args.components)
        paths.DATA_ROOT.mkdir(parents=True, exist_ok=True)
        return pull_r2(days, components) if args.source == "r2" else pull_server(days)
    except Exception as exc:
        # SDK errors can contain request URLs. Report their type without those details.
        detail = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else type(exc).__name__
        print(f"Transfer failed: {detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

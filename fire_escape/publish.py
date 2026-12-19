"""Pack the fire_escape release and publish it where the server can fetch it. No shared folder needed.

    python -m fire_escape.publish                      # pack the release folder and publish it as a GitHub pre-release
    python -m fire_escape.publish --rebuild            # rebuild the release folder first (serving.release)
    python -m fire_escape.publish --archive-only       # only write the archive (to copy by hand, e.g. scp)

Then, on the server (it has no training data and needs none):

    python scripts/install_fire_escape.py --latest     # or --tag fire_escape-v1.0.0-ab12cd34, or --file the.zip

Same transport as every other model here (pipelines/publish_release.py: the `gh` CLI and SMF_GITHUB_REPO), but
one archive instead of loose assets, because this release is a folder: two model bundles, the HRRR adapter
and the fuel grid, which only work together. The archive carries a manifest with the SHA-256 of every file;
the server verifies each one and test-loads the models before it replaces what it is running.

The tag names the content: fire_escape-v<model version>-<first 8 hex of the content hash>. Publishing the same
files twice gives the same tag, and any retrain gives a new one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paths
from smf.archive import sha256, write_archive

# Standard library only up to here, so packing and publishing work from any Python, not just the training venv.
# (--rebuild needs the venv: it imports fire_escape.serving, which needs pandas and the rest.)
RELEASE_DIR = paths.MODELS_DIR / "fire_escape_release"      # where `python -m fire_escape.serving release` writes
ARCHIVE_NAME = "fire_escape_release.zip"
MANIFEST_NAME = "release_manifest.json"
SCHEMA = "fire-escape-release-1"
TAG_PREFIX = "fire_escape-v"
REQUIRED = ("county/bundle.json", "fire/bundle.json", "hrrr_adapter.json", "fuel_grid.npz")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return sha256(stream)


def build_manifest(release_dir: Path) -> dict:
    """Every file of the release with its size and SHA-256, the model versions, and the tag the content earns."""
    release_dir = Path(release_dir)
    files = {path.relative_to(release_dir).as_posix(): {"sha256": _sha256(path), "bytes": path.stat().st_size}
             for path in sorted(release_dir.rglob("*")) if path.is_file() and path.name not in (MANIFEST_NAME, "installed.json")}
    missing = [name for name in REQUIRED if name not in files]
    if missing:
        raise SystemExit(f"{release_dir} is not a complete release (missing {missing}); run `python -m fire_escape.serving release`")
    feature_files = {"physical_danger": "physical_danger", "fire_escape_features": "features",
                     "fire_escape_hrrr_day": "hrrr_day", "fire_escape_predict": "predict"}
    feature_hashes = {
        name: hashlib.sha256(Path(__file__).with_name(file + ".py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name, file in feature_files.items()
    }
    contents = "".join(f"{name}:{spec['sha256']}\n" for name, spec in sorted(files.items()))
    contents += json.dumps(feature_hashes, sort_keys=True)
    content = hashlib.sha256(contents.encode()).hexdigest()
    bundles = {name: json.loads((release_dir / name / "bundle.json").read_text(encoding="utf-8")) for name in ("county", "fire")}
    version = bundles["county"]["version"].removeprefix("fire-escape-")
    manifest = {"schema": SCHEMA, "tag": f"{TAG_PREFIX}{version}-{content[:8]}", "content_sha256": content,
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "advisory_only": True,
                "models": {name: {"version": bundle["version"], "features": len(bundle["features"]),
                                  "dataset_sha256": bundle.get("dataset_sha256")} for name, bundle in bundles.items()},
                "files": files, "feature_hashes": feature_hashes}
    backtest = release_dir / "serving_backtest.json"
    if backtest.is_file():                                          # the headline number travels with the release
        report = json.loads(backtest.read_text(encoding="utf-8"))
        manifest["neris_2026_auc_10ac"] = {label: body["outcomes"]["neris_acres_10"]["model:escape_10ac"]["auc"]
                                           for label, body in report.items()}
    return manifest


def build_archive(release_dir: Path, out_dir: Path) -> tuple[Path, dict]:
    """<out_dir>/fire_escape_release.zip holding the release files and the manifest. Returns (path, manifest)."""
    manifest = build_manifest(release_dir)
    archive = Path(out_dir) / ARCHIVE_NAME
    write_archive(Path(release_dir), archive, manifest)
    return archive, manifest


def publish(archive: Path, manifest: dict, repo: str) -> None:
    """Create the GitHub pre-release for the manifest's tag (or refresh its asset if the tag already exists)."""
    tag = manifest["tag"]
    exists = subprocess.run(["gh", "release", "view", tag, "--repo", repo],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if exists:
        command = ["gh", "release", "upload", tag, str(archive), "--repo", repo, "--clobber"]
    else:
        notes = (f"fire_escape release (advisory only, shadow). Models: {json.dumps(manifest['models'])}. "
                 f"NERIS 2026 AUC, 10+ acre fires: {json.dumps(manifest.get('neris_2026_auc_10ac', {}))}. "
                 f"Install on the server with: python scripts/install_fire_escape.py --tag {tag}")
        command = ["gh", "release", "create", tag, str(archive), "--repo", repo, "--prerelease", "--title", f"fire_escape {tag}",
                   "--notes", notes]
    print(f"Running: {' '.join(command[:6])} ...")
    subprocess.run(command, check=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=None, help="owner/repo (defaults to SMF_GITHUB_REPO)")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the release folder from the current candidates first")
    parser.add_argument("--archive-only", action="store_true", help="write the archive and stop; nothing is uploaded")
    parser.add_argument("--out", type=Path, default=paths.FIRE_ESCAPE_DIR / "release_archive")
    args = parser.parse_args(argv)
    if args.rebuild:
        try:
            from fire_escape import serving
        except ImportError as error:
            raise SystemExit(f"--rebuild needs the training environment ({error}); run it with .venv/Scripts/python.exe") from error
        serving.release()
    archive, manifest = build_archive(RELEASE_DIR, args.out)
    print(f"{archive}  ({archive.stat().st_size / 1e6:.1f} MB, {len(manifest['files'])} files)  tag {manifest['tag']}")
    if args.archive_only:
        print(f"Copy it to the server and run: python scripts/install_fire_escape.py --file {ARCHIVE_NAME}")
        return 0
    repo = args.repo or os.getenv("SMF_GITHUB_REPO")
    if not repo:
        raise SystemExit("No target repo - pass --repo or set SMF_GITHUB_REPO (or use --archive-only)")
    publish(archive, manifest, repo)
    print(f"Published {manifest['tag']} on {repo}. On the server: python scripts/install_fire_escape.py --tag {manifest['tag']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

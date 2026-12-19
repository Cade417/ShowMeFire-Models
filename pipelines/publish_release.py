"""
Publish a locally-trained beta model candidate as a GitHub pre-release, so
it can reach the server via import_model.py without any shared filesystem.

Requires the `gh` CLI, authenticated (`gh auth login`, or reuse the
server's existing GITHUB_TOKEN as GH_TOKEN in the environment).

Usage:
    python pipelines/publish_release.py --model fuel_moisture --repo youruser/ShowMeFire-Models
    python pipelines/publish_release.py --model fuel_moisture --version 1.5.0-beta.1 --repo youruser/ShowMeFire-Models
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.versioning import get_model_entry, load_active_model_path
from models.model_types import KNOWN_MODEL_TYPES
import paths


def _sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def head_to_head_evidence(model_type, artifact_sha256):
    """The saved head-to-head report for THIS artifact (matched by checksum), trimmed to what a reader needs; else None.
    A report written for a different candidate is never attached - it would claim evidence the model does not have."""
    path = paths.REPORTS_DIR / f"{model_type}_head_to_head.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, AttributeError):       # evidence is optional: never stop a publish over it
        return None
    if not isinstance(report, dict):
        return None
    if not artifact_sha256 or (report.get("candidate") or {}).get("sha256") != artifact_sha256:
        return None
    return {"head_to_head": {key: report.get(key) for key in (
        "generated_at", "overall_pass", "failed_gates", "scores", "plain_summary", "row_count", "holdout", "live_model", "gates")}}


def published_asset_problems(tag, repo, asset_paths, run=None):
    """For a tag that already exists: download each model asset GitHub holds under the same filename and compare checksums.
    Returns a list of problems (empty = every local asset is byte-identical to what is published).

    Version numbers are counted separately on every machine, so a tag can already belong to a DIFFERENT model (this PC's
    counter restarted at beta.1 while the live model is release beta.6). Re-uploading with --clobber would silently replace
    the files of that release - possibly the live one."""
    run = run or subprocess.run                    # looked up at call time, so tests that patch subprocess.run still apply
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        for local in asset_paths:
            name = Path(local).name
            result = run(["gh", "release", "download", tag, "--repo", repo, "--dir", tmp, "--pattern", name],
                         capture_output=True, text=True)
            remote = Path(tmp) / name
            if result.returncode != 0 or not remote.is_file():
                problems.append(f"{name}: not in the existing release {tag}")
            elif _sha256(remote) != _sha256(local):
                problems.append(f"{name}: the release {tag} already holds a DIFFERENT file with this name")
    return problems


def publish(model_type, version=None, repo=None, run=None, dry_run=False):
    run = run or subprocess.run                    # looked up at call time, so tests that patch subprocess.run still apply
    repo = repo or os.getenv("SMF_GITHUB_REPO")
    if not repo:
        raise SystemExit("No target repo - pass --repo or set SMF_GITHUB_REPO (e.g. youruser/ShowMeFire-Models)")

    entry = get_model_entry(model_type)
    beta = entry.get("beta")
    if not beta:
        hint = {
            "fire_behavior_static": "run pipelines/register_fire_behavior_static.py first",
            "ground_cover_static": "run pipelines/register_ground_cover_static.py first",
        }.get(model_type, "train one first")
        raise SystemExit(f"No beta candidate registered for {model_type!r} - {hint}")
    if version and beta["version"] != version:
        raise SystemExit(f"Requested version {version!r} does not match current beta {beta['version']!r}")

    # Tag by identity (family + date + checksum, models/identity.py): unique by content, so a tag can never already belong to a
    # different model. Records made before identities existed keep the old per-machine counter tag.
    from models import identity as model_identity
    identity = beta.get("identity")
    tag = model_identity.to_tag(identity) if identity else f"{model_type}-v{beta['version']}"

    with tempfile.TemporaryDirectory() as tmp:
        meta_path = Path(tmp) / "metadata.json"
        asset_paths = []
        published_assets = {}
        if beta.get("assets"):
            for role, asset in beta["assets"].items():
                path = paths.DATA_ROOT / asset["file"]
                if not path.is_file():
                    raise SystemExit(f"Registered release asset is missing: {role} -> {path}")
                asset_paths.append(str(path))
                published_assets[role] = {**asset, "filename": path.name}
        else:
            # Only single-file candidates (no `assets` dict) rely on beta["file"]
            # via load_active_model_path - multi-asset bundles that lack a
            # model/checkpoint/static_bundle role leave beta["file"] as None,
            # so calling this unconditionally would crash before ever reaching
            # the assets branch above.
            asset_paths.append(str(load_active_model_path(model_type, channel="beta")))
        meta_path.write_text(json.dumps({
            "model_type": model_type,
            "identity": identity,
            "version": beta["version"],
            "performance": beta.get("performance", {}),
            "trained_at": beta.get("trained_at"),
            # Preserve the complete training contract for the API-side
            # promotion gates. Without this, imported candidates appear to
            # have good scores but are missing all required metadata.
            "model_metadata": beta.get("metadata", {}),
            "assets": published_assets,
            # The evidence this exact model passed, if there is a head-to-head report for it (not some other candidate's).
            "evidence": head_to_head_evidence(model_type, beta.get("sha256")),
        }, indent=2))

        if dry_run:
            sha = beta.get("sha256")
            attached = head_to_head_evidence(model_type, sha) is not None
            lines = [
                "DRY RUN - nothing is published.",
                f"  family   {model_type}",
                f"  identity {identity or '(none: older record)'}",
                f"  tag      {tag}",
                f"  repo     {repo}",
                f"  sha256   {sha or '(multi-asset bundle)'}",
                "  assets   " + ", ".join(Path(a).name for a in asset_paths),
                "  evidence " + ("attached (head-to-head for this exact model)" if attached else "none for this exact model"),
            ]
            print(os.linesep.join(lines))
            return {"tag": tag, "identity": identity, "assets": [Path(a).name for a in asset_paths], "dry_run": True}

        exists = run(
            ["gh", "release", "view", tag, "--repo", repo],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode == 0
        if exists:
            problems = published_asset_problems(tag, repo, asset_paths, run=run)
            if problems:
                raise SystemExit(
                    f"Refusing to publish: the tag {tag} already exists on {repo} and is a different model.\n  - "
                    + "\n  - ".join(problems)
                    + "\nNothing was uploaded. This happens when this computer's version counter reaches a number another "
                      "machine already published. Train/register a new candidate (or bump the version) so it gets an unused tag.")
            # Same model files already published: only refresh metadata.json (the repaired promotion contract).
            # The model files themselves are never re-uploaded.
            cmd = ["gh", "release", "upload", tag, str(meta_path), "--repo", repo, "--clobber"]
        else:
            cmd = [
                "gh", "release", "create", tag,
                *asset_paths, str(meta_path),
                "--repo", repo,
                "--prerelease",
                "--title", identity or f"{model_type} {beta['version']}",
                "--notes", f"Beta candidate for {model_type}. Performance: {json.dumps(beta.get('performance', {}))}",
            ]
        print(f"Running: {' '.join(cmd)}")
        run(cmd, check=True)

    print(f"\nPublished {tag} as a pre-release on {repo}.")
    print("Next: import it on the server (Admin > Models > Import from GitHub Release), shadow-test it, then promote it THERE.\n"
          "Do not change the release flag by hand: the server marks the live release (and writes live.json) when it promotes.")
    return {"tag": tag, "identity": identity, "assets": [Path(a).name for a in asset_paths], "dry_run": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publish a beta model candidate as a GitHub pre-release")
    parser.add_argument("--model", required=True, choices=sorted(KNOWN_MODEL_TYPES))
    parser.add_argument("--version", default=None, help="Beta version to publish (defaults to the current beta)")
    parser.add_argument("--repo", default=None, help="owner/repo (defaults to SMF_GITHUB_REPO env var)")
    args = parser.parse_args()

    publish(args.model, version=args.version, repo=args.repo)

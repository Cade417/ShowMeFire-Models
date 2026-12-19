"""Validate and register a ground-cover static bundle as a beta release.

Asset-only release (like fire_behavior_static): an immutable 480 m land-cover and fuel
share grid, not a fitted model.  See api/docs/ground_cover_product_plan.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.versioning import register_trained_model
from static_features.build_ground_cover_bundle import validate_bundle


def register(bundle: Path, manifest: Path | None = None, bump: str = "patch") -> str:
    bundle = bundle.resolve()
    manifest = (manifest or bundle.with_suffix(".json")).resolve()
    if not bundle.is_file():
        raise FileNotFoundError(f"Bundle not found: {bundle}")
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")

    validated = validate_bundle(bundle, manifest)
    products = (validated.get("source_manifest") or {}).get("products") or {}
    version = register_trained_model(
        model_type="ground_cover_static",
        performance={
            "bundle_version": validated["bundle_version"],
            "valid_cell_fraction": validated["cells_valid_fraction"],
        },
        bump=bump,
        channel="beta",
        assets={
            "static_bundle": {
                "path": bundle,
                "grid_fingerprint": validated["grid_fingerprint"],
                "schema_version": validated["schema_version"],
            },
            "static_manifest": {"path": manifest},
        },
        metadata={
            "bundle_schema_version": validated["schema_version"],
            "bundle_version": validated["bundle_version"],
            "grid_fingerprint": validated["grid_fingerprint"],
            "cell_size_m": validated["cell_size_m"],
            "nlcd_release": (products.get("nlcd_class") or {}).get("source_release"),
            "landfire_release": (products.get("fbfm40") or {}).get("source_release"),
            "promotion_gates": {"static_bundle_validated": True},
            "shadow_required": False,
        },
    )
    print(json.dumps({
        "model_type": "ground_cover_static",
        "version": version,
        "bundle": str(bundle),
        "manifest": str(manifest),
    }, indent=2))
    return version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate and register an immutable ground-cover static bundle"
    )
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--bump", choices=["major", "minor", "patch"], default="patch")
    args = parser.parse_args()
    register(args.bundle, args.manifest, args.bump)

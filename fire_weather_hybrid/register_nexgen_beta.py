"""Register a verified NEXGEN-FIREWX candidate for advisory beta evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.versioning import get_model_entry, register_trained_model
from risk_fusion.rule_uncertainty import category_vectorized
from spatial.rule_contract import RULE_SPEC
from .station_mos import NEXGEN_ASSET_FILENAMES, StationMOS
from .trees import sha256

MODEL_TYPE = "nexgen_firewx"


def register(candidate: Path) -> str:
    assets = {role: candidate / filename for role, filename in NEXGEN_ASSET_FILENAMES.items()}
    model = StationMOS(candidate, RULE_SPEC, category_vectorized)
    report = json.loads(assets["evaluation"].read_text())
    if (model.meta.get("model_name") != "NEXGEN-FIREWX" or not model.meta.get("model_version")
            or model.risk_tree is None or not model.risk_models
            or report.get("model_name") != model.meta["model_name"]
            or report.get("model_version") != model.meta["model_version"]
            or not all(report.get(key, {}).get("rows", 0) > 0 for key in
                       ("historical_frozen", "historical_challenge", "modern_frozen", "modern_forward"))):
        raise ValueError("NEXGEN beta requires a versioned risk bundle and matching evaluation report")
    current = get_model_entry(MODEL_TYPE).get("beta") or {}
    if {role: asset["sha256"] for role, asset in current.get("assets", {}).items()} == {
            role: sha256(path) for role, path in assets.items()}:
        return current["version"]
    return register_trained_model(
        MODEL_TYPE, channel="beta", assets=assets, performance=report,
        metadata={"model_name": model.meta["model_name"], "model_version": model.meta["model_version"],
                  "trained_through": model.meta["trained_through"], "advisory_only": True,
                  "rule_digest": model.meta["rule_digest"]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    print(f"Registered {MODEL_TYPE} beta {register(parser.parse_args().candidate)}")

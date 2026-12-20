"""Export only serving code into an API checkout, with a parity manifest."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
from .trees import sha256

MODULES = ("__init__.py", "contracts.py", "regrid.py", "criteria.py", "risk.py", "moisture.py", "trees.py", "runtime.py", "verification.py", "sources.py", "weathernext.py", "fuel_state.py", "corrections.py", "behavior.py", "fuel_models.json", "station_mos.py")


def export(api_root):
    source = Path(__file__).parent
    target = Path(api_root)/"services"/"fire_weather_hybrid"
    target.mkdir(parents=True, exist_ok=True)
    for name in MODULES:
        shutil.copyfile(source/name, target/name)
    (target/"runtime_manifest.json").write_text(json.dumps({name: sha256(source/name) for name in MODULES}, indent=2)+"\n")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-root", required=True, type=Path)
    print(export(parser.parse_args().api_root))


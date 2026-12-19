"""Registry entries and scaffolding for models made with `smf new-model`.

`custom_models/targets.json` lists them; pipeline/registry.py turns each into a normal TrainTarget at import, so
`smf run`, `smf report` and the dashboard treat a custom model exactly like a built-in one.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PACKAGE_DIR = Path(__file__).resolve().parent
TARGETS_FILE = PACKAGE_DIR / "targets.json"
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
STEP_FILES = (("build", "build", "Check the table and split it by time"),
              ("train", "train", "Train the model on the older rows"),
              ("evaluate", "evaluate", "Test it on the newer rows it never saw"),
              ("register", "register", "Mark the candidate ready, only if the test passed"))


def load_entries() -> List[dict]:
    try:
        entries = json.loads(TARGETS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e for e in entries if isinstance(e, dict) and NAME_PATTERN.match(str(e.get("model_type", "")))
            and (PACKAGE_DIR / str(e["model_type"])).is_dir()]


def build_targets(TrainTarget, TrainStep, paths) -> list:
    """TrainTarget objects for every entry. The classes are passed in so this module never imports the registry."""
    targets = []
    for entry in load_entries():
        name = entry["model_type"]
        steps = [TrainStep(label=label, module=f"custom_models.{name}.{module}", stage=stage)
                 for (module, _file, label), stage in zip(STEP_FILES, ("build", "train", "evaluate", "register"))]
        targets.append(TrainTarget(
            model_type=name, label=entry.get("label") or name, steps=steps,
            report_path=paths.DATA_ROOT / "custom" / name / "report.json", report_adapter="gates", custom=True,
            note=entry.get("note") or f"Your own model. Put its table at {paths.DATA_ROOT / 'custom' / name / 'dataset.csv'}."))
    return targets


_WRAPPER = '''"""{what}. This file is yours to edit: the shared logic is in custom_models/runtime.py."""
import sys

from custom_models import runtime

NAME = "{name}"

if __name__ == "__main__":
    sys.exit(runtime.run_step("{step}", NAME))
'''

_README = """# {label}

Made with `smf new-model`. {description}

## What to do

1. Put your table at `{dataset}`
   A CSV with one row per example: a `{target}` column (what to predict), {date_hint}and number columns the model can learn from.
2. Open the dashboard, pick **{label}**, and press **Train**. Or from a terminal: `.\\smf run {name}`.
3. Read the scorecard. It only passes if the model beats "just guess the average" on newer rows it never saw.

## Settings (`config.json`)

| Setting | Meaning |
| --- | --- |
| `kind` | `regression` predicts a number; `classification` predicts yes/no (the target column is 0 or 1) |
| `target` | the column to predict |
| `date_column` | used to put the oldest rows in training and the newest in testing. Keep it - a random split makes scores look better than they are |
| `drop_columns` | columns to ignore: ids, names, and anything that would give the answer away |
| `test_fraction` | share of the newest rows held back for the test |
| `improvement_required` | how much better than the baseline the model must be (0.05 = 5%) |
| `model` | XGBoost settings |

Nothing here touches the shared model registry. A passing run marks the candidate ready under
`{work}`; putting it into the website or API is a separate step.
"""


def create(name: str, label: str = "", kind: str = "regression", target: str = "target",
           date_column: str = "date", description: str = "", data_root: Path = None) -> dict:
    """Make the model folder, config and registry entry. Returns {"name", "folder", "dataset", "readme"}."""
    import paths
    from models.model_types import KNOWN_MODEL_TYPES
    from pipeline.registry import TRAIN_TARGETS_BY_TYPE

    taken = set(KNOWN_MODEL_TYPES) | {n for n, t in TRAIN_TARGETS_BY_TYPE.items() if not t.custom} | {"detection_confidence"}
    data_root = Path(data_root or paths.DATA_ROOT)
    if not NAME_PATTERN.match(name or ""):
        raise ValueError("The name must be 3-41 characters: lowercase letters, digits and underscores, starting with a letter "
                         "(for example `grass_fire_risk`).")
    if kind not in ("regression", "classification"):
        raise ValueError("kind must be 'regression' or 'classification'.")
    if name in taken or name in {e["model_type"] for e in load_entries()} or (PACKAGE_DIR / name).exists() or name in ("runtime", "targets"):
        raise ValueError(f"A model called {name!r} already exists. Pick another name.")
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_ ]{0,60}$", target or ""):
        raise ValueError("target must be a column name (letters, digits, underscores).")
    label = (label or name.replace("_", " ").capitalize()).strip()[:80]

    folder = PACKAGE_DIR / name
    folder.mkdir()
    (folder / "__init__.py").write_text(f'"""{label} - made with smf new-model."""\n', encoding="utf-8")
    for module, _file, step_label in STEP_FILES:
        (folder / f"{module}.py").write_text(_WRAPPER.format(what=step_label, name=name, step=module), encoding="utf-8")
    config = {"kind": kind, "target": target, "date_column": date_column, "drop_columns": [], "test_fraction": 0.2}
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    dataset = data_root / "custom" / name / "dataset.csv"
    readme = _README.format(label=label, name=name, description=description.strip() or "A model trained on your own table.",
                            dataset=dataset, target=target, work=dataset.parent / "candidate",
                            date_hint=f"a `{date_column}` column (so old rows train and new rows test), " if date_column else "")
    (folder / "README.md").write_text(readme, encoding="utf-8")
    dataset.parent.mkdir(parents=True, exist_ok=True)

    entries = []
    try:
        entries = json.loads(TARGETS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    entries.append({"model_type": name, "label": label, "kind": kind,
                    "note": f"Your own model ({kind}). Table: {dataset}. {description.strip()}".strip()})
    TARGETS_FILE.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return {"name": name, "folder": str(folder), "dataset": str(dataset), "readme": str(folder / "README.md")}

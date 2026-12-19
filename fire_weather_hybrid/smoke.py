"""Exercise the actual CPU serving path on a recorded native-weather patch."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .runtime import Predictor
from .trees import Bundle
from .train import write_json


def smoke(directory, shard):
    bundle = Bundle(directory)
    predictor = Predictor(bundle)
    with np.load(shard,allow_pickle=False) as data:
        patch = data["inputs"][-1]
    fields = {name:patch[index] for index,name in enumerate(bundle.manifest["spatial"]["channels"])}
    shape = patch.shape[-2:]
    for fuel in (1,10,100,1000):
        fields.setdefault(f"fm{fuel}_pct",np.full(shape,np.nan,"float32"))
    evidence = json.loads((Path(shard).parent/"manifest.json").read_text())
    evaluation=json.loads((Path(directory)/"evaluation.json").read_text())
    if evidence.get("feature_channel_stage")=="post_corrections" or (Path(shard).parent==Path(directory)/"spatial-data" and evaluation.get("stack_order")):
        fields["weather_bias_applied"]=np.ones(shape,"float32")
        fields["fuel_bias_applied"]=np.ones(shape,"float32")
    example = evidence["examples"][-1]
    result = predictor.predict_hour(fields,example["valid_time"],example["issued_at"])
    finite = np.isfinite(result["danger_category"])
    if not finite.any() or not np.isin(result["danger_category"][finite],[0,1,2,3,4]).all():
        raise ValueError("CPU inference produced invalid categories")
    report = {"status":"pass","scope":"diagnostic native-weather patch","shape":list(shape),"valid_cells":int(finite.sum()),
              "provider":"CPUExecutionProvider","model_version":bundle.manifest["version"],
              "danger_categories":np.unique(result["danger_category"][finite]).astype(int).tolist(),
              "missing_fuel_classes":[fuel for fuel in (1,100,1000) if not np.isfinite(result[f"fm{fuel}_pct"]).any()],
              "note":"Execution check only; not independent forecast verification."}
    write_json(Path(directory)/"cpu_smoke.json",report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--shard",type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(smoke(args.bundle,args.shard)))


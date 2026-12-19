# Attic

Scripts nothing runs any more. They were moved here (with `git mv`, so their history is intact) instead of
deleted; restore one with `git mv attic/<file> pipelines/`.

| File | What it was | Replaced by |
|---|---|---|
| `trainnewmodel.sh` | The original 8-phase fuel-moisture retrain shell script | `pipelines/retrain_fuel_moisture.py` (`smf run fuel_moisture`) |
| `predict.py` | One-off prediction check that the shell script pointed at | the model registry and `model_lab/` |
| `test2.py`, `test3.py` | Feature-importance printouts | - |
| `test_hrrr.py` | A debug probe for one HRRR file (not a test) | `smf doctor`, `smf status` |

Delete this folder whenever you are sure nothing here is missed.

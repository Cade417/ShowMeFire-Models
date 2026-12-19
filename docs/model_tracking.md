# Keeping track of models

Three things, each answering one question.

| Question | Where | Command |
|---|---|---|
| Is the data current, and what needs retraining? | `smf/keepup.py` | `keep_up.bat` or `smf keepup` |
| Which model versions exist, and where is each? | `pipeline/model_ledger.py` | `smf models` |
| Was a new model honestly better than the live one? | `pipeline/frozen_test.py`, `pipeline/headtohead.py` | `smf run <model>`, `smf report <model>` |

None of them trains, releases, promotes, or deletes anything. Those stay manual.

## The name of a model

`<family>@<YYYY.MM.DD>-<sha8>`, for example `fuel_moisture@2026.12.18-d75af132` (`models/identity.py`).
It is built from the model file's checksum, so the same model has the same name on this PC, on GitHub (the release tag is the same
text with `-` instead of `@`) and on the server, and a changed file can never keep its name. The old `0.0.1-beta.N` counter is
per-machine and is shown only as "local version" or "(old counter name)"; do not identify a model by it.

Multi-file models (for example `ensemble_fire_danger`) hash their files together. The api repo and this repo currently do that
differently, so such a model gets a different name on the server than here until the two copies of `models/identity.py` are made
identical. `smf models` prints a warning while they differ. Single-file models are unaffected.

## The status of a model version

One word, worked out from facts, never typed in:

- **local**: trained here and in this PC's registry; nothing has left this PC.
- **published**: a GitHub release exists (a pre-release is the normal state until the server promotes it).
- **live**: the server's `live.json` names it, or, when there is none, it is the newest release GitHub does not mark as a pre-release.
- **retired**: it was live and another model replaced it.

The training PC cannot see the server's shadow test, so shadow is not a status here. `smf models --refresh` asks GitHub; without it,
the last answer is shown with its date. The ledger file is `<data root>/model_ledger.json`; `smf release` and `smf run` update it.

## How a new model is judged

Test days are chosen once, by rule, in whole weeks (`pipeline/frozen_test.py`): one week in four, with two days either side left
out of training. No model is ever trained on them, so every model, past and future, can be scored on the same days. Scores are shown
for typical weather and for extreme weather (tails of humidity, temperature, wind, rain, decided from the inputs, never the answer),
plus a balanced score that weights the two 50/50. A candidate must beat the live model on all days and not be worse in extreme
weather, and the gain must survive resampling whole days.

A live model trained before the frozen set existed is compared only on test days after its training ended, so early comparisons
may have too few days and wait. Models trained under the frozen set record which days they held out, and are compared on all of them.

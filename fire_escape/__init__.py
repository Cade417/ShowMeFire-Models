"""fire_escape: given that a wildfire starts here today, how likely is it to get away?

A trained model, unlike the Physical Fire Danger Index it uses as an input. Gradient-boosted trees fitted
to the final size of every reported Missouri wildfire from 1992 to 2020 (FPA-FOD) against the weather of
its discovery day (gridMET), the rain before it, the slow fuel state, the season and the fuels around it.
Two outputs, each a calibrated probability: final size of 10 acres or more, and of 100 acres or more.

    python -m fire_escape.download         # FPA-FOD and gridMET; no account needed
    python -m fire_escape.build_dataset    # one row per fire -> paths.FIRE_ESCAPE_DATASET
    python -m fire_escape.train            # fit, score by held-out years, write the candidate bundle and report

What it is not: the chance that a fire starts (risk_fusion's question), and not a forecast of a particular
fire. It is conditional on a fire having been reported, so it inherits every bias in what gets reported;
see build_dataset.py. ADVISORY ONLY until it has been scored on fires it has never seen in live use.

physical_danger.py is a byte-identical mirror of api/services/fire_weather/physical_danger.py
(api/core/contract_mirrors.json).
"""

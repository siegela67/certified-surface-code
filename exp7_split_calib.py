"""Timing calibration for splitting on a quieter machine (<= 2 concurrent jobs on 4 performance cores): one run per
(cell, steps), same settings as exp7_split.py.  -> results/exp7_split_calib.json"""
import json, time
import numpy as np
from splitting import estimate, Code
out = []
for d, p in ((11, 0.001), (15, 0.001), (21, 0.001), (21, 0.01)):
    N0 = {11: 120_000, 15: 200_000, 21: 520_000}[d]; code = Code(d)
    for steps in (4000, 16000, 64000):
        o = estimate(d, p, 0.06, N0, 128, steps, np.random.default_rng(99_000 + d + steps), code=code)
        o.pop("diag"); out.append(o); json.dump(out, open("results/exp7_split_calib.json", "w"), indent=1)
        print(d, p, steps, f"{o['est']:.4e}", f"{o['sec_total']:.1f}s", flush=True)
print("done")

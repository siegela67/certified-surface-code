"""Experiment 7: coverage of the certified interval against the EXACT P_L (d = 5, all 2^25 configurations, exact5.json).
eps = 0.1; delta in {0.05, 0.5}; 300 independent runs per cell; seeds 76000 + ...  -> results/exp7_coverage5.json"""
import json, time
import numpy as np
from certify import certify
from multilevel import Context
from bound import window_walk_logcounts
ex = json.load(open("results/exact5.json"))["P"]; out = []; lc = window_walk_logcounts(5, 8)[0]
for p in (0.001, 0.005, 0.01, 0.02):
    ctx = Context(5, p); P = ex[str(p)]
    for delta in (0.05, 0.5):
        inside, widths, st, mid_err = [], [], {}, []
        for r in range(300):
            o = certify(5, p, eps=0.1, delta=delta, Jmax=3, budget_s=120, rng=np.random.default_rng(76000 + 1000 * int(p * 1000) + 500 * (delta == 0.5) + r), ctx=ctx, logcounts=lc)
            inside.append(o["L"] <= P <= o["U"]); widths.append(o["rel_width"]); st[o["status"]] = st.get(o["status"], 0) + 1
            mid_err.append(abs(o["P_mid"] / P - 1))
        row = dict(d=5, p=p, delta=delta, reps=300, exact=P, coverage=float(np.mean(inside)), misses=int(300 - np.sum(inside)),
                   median_rel_width=float(np.median(widths)), status=st, max_mid_rel_err=float(np.max(mid_err)), median_mid_rel_err=float(np.median(mid_err)))
        print(row, flush=True); out.append(row); json.dump(out, open("results/exp7_coverage5.json", "w"), indent=1)
print("done")

"""Experiment 7: matched splitting/MCMC runs (splitting.py).  Usage: python exp7_split.py d p
Chain lengths 4k, 16k, 64k steps per ladder level (K = 128 chains), 10 independent replicates each, p0 = 0.06,
N0 chosen for ~2000 failures at p0.  Seeds: 10_000*d + 1000*log10-ish index + replicate (recorded per run)."""
import json, sys, time
import numpy as np
from splitting import estimate, Code
d, p = int(sys.argv[1]), float(sys.argv[2])
N0 = {11: 120_000, 15: 200_000, 21: 520_000}[d]; R = 10; out = []
t0 = time.perf_counter(); code = Code(d); setup = time.perf_counter() - t0
for steps in (4000, 16000, 64000):
    for r in range(R):
        seed = 10_000 * d + int(p * 1e5) + 100 * (steps // 4000) + r
        o = estimate(d, p, 0.06, N0, 128, steps, np.random.default_rng(seed), code=code)
        o.update(seed=seed, rep=r, sec_code_setup=setup); out.append(o)
        print(f"{time.strftime('%H:%M:%S')} d={d} p={p} steps={steps} rep={r}: est {o['est']:.4e}  {o['sec_total']:.1f}s  "
              f"max rhat {o['max_rhat']:.2f}", flush=True)
        json.dump(out, open(f"results/exp7_split_{d}_{p}.json", "w"), indent=1)
print("done")

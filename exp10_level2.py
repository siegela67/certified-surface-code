"""Experiment 10, supplement: resolve level 2 alone at d = 7, p = 0.02 (code-capacity), so the lower side of the
cross-check L_2 <= R_1 has power.  Fixed n = 20000 level-2 draws, fresh seed, betting CS at alpha = delta/3 (the level-2
share inside the J = 2 runs).  Statement: R_1 in [L_2, U_2 + B_2] with probability >= 1 - alpha (B_2 deterministic).
Usage: python exp10_level2.py -> results/exp10_level2.json"""
import json, platform, time
import scipy, pymatching
import numpy as np
from multilevel import Context, LevelPath, run_level
from bound import window_walk_logcounts, residual_bound
from ci import BettingCS

d, p, delta, N, SEED = 7, 0.02, 0.05, 20000, 101200
alpha = delta / 3
t0 = time.perf_counter(); ctx = Context(d, p); lev = LevelPath(ctx, 2); t_setup = time.perf_counter() - t0
rng = np.random.default_rng(SEED); y, sec = run_level(ctx, lev, rng, N, chunk=2000)
cs = BettingCS(alpha).update(np.minimum(y / lev.Z, 1.0)); lo, hi = cs.interval()
lc = window_walk_logcounts(d, 8)[0]; B1 = residual_bound(lc, d, p, 1)[0]; B2 = residual_bound(lc, d, p, 2)[0]
tb = json.load(open("results/tight_bound.json"))["7"]["J"]["1"]["bounds"][str(p)]["new"]
out = dict(d=d, p=p, alpha=alpha, n=N, seed=SEED, Z2=lev.Z, est=float(y.mean()), L2=lev.Z * lo, U2=lev.Z * hi,
           contributing=float((y > 0).mean()), B1=B1, B2=B2, R1_lower=lev.Z * lo, R1_upper=lev.Z * hi + B2,
           tight_bound_R1=tb, sec_setup=t_setup, sec_sampling=sec,
           env=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    pymatching=pymatching.__version__, machine=platform.machine()))
print(json.dumps(out, indent=1)); json.dump(out, open("results/exp10_level2.json", "w"), indent=1)

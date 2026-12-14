"""The sampled witness count agrees with exact enumeration (tight_bound.py) at d = 5, 7."""
import json, numpy as np
from multilevel import Context
from stat_bound import witness_draws
from math import comb

tb = json.load(open("results/tight_bound.json")); rng = np.random.default_rng(5)
for d, J in ((5, 0), (5, 1), (5, 2), (7, 0), (7, 1)):
    ctx = Context(d, 0.01); L = d + 2 * J + 2; t = (L + 1) // 2
    exact = tb[str(d)]["J"][str(J)]["counts"][str(L)]["distinct_uncovered_minimal"]   # first exact length: no minimality applied
    v = witness_draws(ctx, J, J + 1, rng, 40000)
    scale = float(ctx.wf(J + 1).N_exact) * comb(L, t); est = scale * v.mean(); se = scale * v.std() / np.sqrt(len(v))
    z = (est - exact) / se
    print(f"d={d} J={J} L={L}: exact C = {exact}, sampled {est:.1f} ± {se:.1f} (z = {z:.2f}); overlap factor N C(L,t)/C = {scale / exact:.1f}")
    assert abs(z) < 4
print("ok")

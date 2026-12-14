"""Experiment 7 (final review): fresh statistical witness bounds for the d = 21 anchor cells, with J FIXED IN ADVANCE.

The Exp 6 runs chose J with a pilot among candidate bounds B_1, B_2, B_3, each holding with probability 0.99 on its own;
selecting among them costs up to 3 x 0.01 (union bound).  Here J is fixed before any sampling (J = 3 for p = 0.01,
J = 2 for p = 0.005, eps = 0.05, the choices the Exp 6 pilots made), and C_{L,J} is re-sampled with a new seed, so the
bound used holds with probability >= 1 - delta_B, delta_B = 0.01, with no selection.
Usage: python exp7_witness21.py J  -> results/exp7_witness21_J{J}.json"""
import json, sys, time
from math import comb
import numpy as np
from scipy.special import logsumexp
from multilevel import Context
from stat_bound import witness_draws
from bound import window_walk_logcounts, log_tail
from ci import BettingCS

J = int(sys.argv[1]); d = 21; M = 400; dB = 0.01; seed = 7000 + J
rng = np.random.default_rng(seed); t_all = time.perf_counter()
ctx = Context(d, 0.01); t0 = time.perf_counter(); lc = window_walk_logcounts(d, 8)[0]; t_lc = time.perf_counter() - t0
b = J + 1; L = d + 2 * b; t = (L + 1) // 2
t0 = time.perf_counter()
for j in range(2, b + 1):
    ctx.wf(j)                                   # window DPs for the coverage test (levels 2..J) and for length L
t_wf = time.perf_counter() - t0; t0 = time.perf_counter()
v = witness_draws(ctx, J, b, rng, M, chunk=50); t_draw = time.perf_counter() - t0
scale = float(ctx.wf(b).N_exact) * comb(L, t); lo, hi = BettingCS(dB).update(v).interval()
out = dict(d=d, J=J, L=L, t=t, M=M, seed=seed, delta_B=dB, C_hat=scale * v.mean(), C_up=scale * hi, nonzero=float((v > 0).mean()),
           sec_logcounts=t_lc, sec_window_dp=t_wf, sec_witness_draws=t_draw, sec_total=time.perf_counter() - t_all, bounds={})
for p in (0.005, 0.01):
    rest = np.arange(L + 2, len(lc), 2); tl = [lc[k] + log_tail(k, p) for k in rest]
    tail = float(np.exp(logsumexp([x for x in tl if np.isfinite(x)])))
    out["bounds"][str(p)] = dict(sampled=scale * hi * p ** t, tail=tail, B=scale * hi * p ** t + tail)
print(json.dumps(out, indent=1)); json.dump(out, open(f"results/exp7_witness21_J{J}.json", "w"), indent=1)

"""Experiment 8b: direct Monte Carlo vs the certified importance sampler at d = 5, p = 0.01.

Direct MC: all 25 data qubits iid Bernoulli(p), every pattern decoded with the same decoder object and fails() as
the importance sampler (PyMatching 2.4.0, uniform weights, same tie-breaking).  N is fixed before the production
run: N = 10^7, chosen so that ~2,700 failures (P_L ~ 2.7e-4, the earlier d = 5 coverage runs) give a 95% Clopper-Pearson interval of
relative width ~7.5%.  Seed 84000.
Certified sampler: certify(d=5, p=0.01, eps=0.04, delta=0.05), J chosen by the pilot (Proposition 6 bound, which is
deterministic: no residual draws, and pilot selection is allowed).  eps = 0.04 makes the stopping width
(U - L <= 2 eps L) ~8%, comparable to the MC interval.  Seeds 84100 + r, r = 0..9.
Both are compared with the exact P_L from results/exact5.json (all 2^25 patterns).
Run: python exp8_d5_mc.py | tee results/exp8_log_d5_mc.txt  -> results/exp8_d5_mc.json  (needs results/exact5.json)
"""
import json, platform, time
import pymatching
import numpy as np
from scipy.stats import beta
from surface import fails
from multilevel import Context
from bound import window_walk_logcounts
from certify import certify

d, p, N, CHUNK, SEED = 5, 0.01, 10_000_000, 1_000_000, 84000
exact = json.load(open("results/exact5.json"))["P"][str(p)]
ctx = Context(d, p)                                     # one decoder object, shared by both methods

def clopper_pearson(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)

rng = np.random.default_rng(SEED); k = 0; t0 = time.perf_counter()
for i in range(N // CHUNK):
    x = (rng.random((CHUNK, ctx.n)) < p).astype(np.uint8)
    k += int(fails(x, ctx.HZ, ctx.L, ctx.mt).sum())
t_mc = time.perf_counter() - t0
lo, hi = clopper_pearson(k, N)
mc = dict(method="direct MC", seed=SEED, trials=N, decoder_calls=N, failures=k, P_hat=k / N, CI95=[lo, hi],
          rel_width=(hi - lo) / (k / N), contains_exact=lo <= exact <= hi, sec=t_mc)
print(json.dumps(mc), flush=True)

lc = window_walk_logcounts(d, 8)[0]; runs = []
for r in range(10):
    o = certify(d, p, eps=0.04, delta=0.05, Jmax=3, budget_s=600, rng=np.random.default_rng(84100 + r), ctx=ctx, logcounts=lc)
    run = dict(seed=84100 + r, status=o["status"], J=o["J"], P_mid=o["P_mid"], CI95=[float(o["L"]), float(o["U"])],
               rel_width=float((o["U"] - o["L"]) / o["P_mid"]), contains_exact=bool(o["L"] <= exact <= o["U"]),
               level_draws=o["n"], level_names=o["level_names"], pilot_draws=o["pilot_draws"], residual_draws=0,
               decoder_calls=int(sum(o["n"]) + o["pilot_draws"]), B=o["B"], Pmin=o["Pmin"],
               level_est=o["level_est"], sec_total=o["sec_total"], sec_sampling=o["sec_sampling"], sec_setup=o["sec_setup"])
    print(json.dumps(run), flush=True); runs.append(run)
calls = np.array([r_["decoder_calls"] for r_ in runs]); widths = np.array([r_["rel_width"] for r_ in runs])
summary = dict(median_decoder_calls=float(np.median(calls)), range_decoder_calls=[int(calls.min()), int(calls.max())],
               median_rel_width=float(np.median(widths)), all_contain_exact=all(r_["contains_exact"] for r_ in runs),
               median_sec=float(np.median([r_["sec_total"] for r_ in runs])),
               mc_calls_over_is_calls=float(N / np.median(calls)))
env = dict(python=platform.python_version(), numpy=np.__version__, pymatching=pymatching.__version__, machine=platform.machine())
out = dict(d=d, p=p, exact=exact, mc=mc, certified=runs, summary=summary, env=env)
print(json.dumps(summary)); json.dump(out, open("results/exp8_d5_mc.json", "w"), indent=1)

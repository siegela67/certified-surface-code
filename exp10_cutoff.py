"""Experiment 10: cross-check of the residual bound by raising the cutoff J -> J+1 (code-capacity model).

Model: rotated code, iid data-qubit X errors, perfect syndromes, PyMatching uniform weights (surface.py), the paper's
setting.  One case: d = 7, p = 0.02, J = 1 vs J + 1 = 2, delta = 0.05.

Identity: R_J = P_{J+1} + R_{J+1}  (level J+1 = failures with an event of level J+1 and none of levels 0..J).
From the J+1 run:  L_{J+1} <= R_J <= U_{J+1} + B_{J+1},  where [L_{J+1}, U_{J+1}] = Z_{J+1} x (betting CS of level J+1,
at alpha = delta/(J+2)) and B_{J+1} is Proposition 6 (deterministic).  So the cross-check range holds with probability
>= 1 - delta/(J+2) on its own, and it is part of the same union-bound event as the J+1 run's P_L interval (>= 1 - delta).
B_J, B_{J+1} (Prop. 6, window-walk counts r = 8) and the distinct-witness bound from tight_bound.json are deterministic.

Runs (fresh Context each, so setup time is counted per run):
  A: J = 1, eps = 0.10     B: J = 2, eps = 0.10      (comparable targets, both feasible)
  C: J = 1, eps = 0.05     D: J = 2, eps = 0.05      (C is expected to stop at the residual floor B_1 > 2 eps U)
Plus a direct-MC sanity reference for P_L (not certified).
Usage: python exp10_cutoff.py -> results/exp10_cutoff.json"""
import json, platform, time
import scipy, pymatching
import numpy as np
from certify import certify
from multilevel import Context
from bound import window_walk_logcounts, residual_bound
from surface import check_code, make_decoder, fails

d, p, delta, BUDGET = 7, 0.02, 0.05, 1800
RUNS = [("A", 1, 0.10, 101000), ("B", 2, 0.10, 101001), ("C", 1, 0.05, 101002), ("D", 2, 0.05, 101003)]
MC_SEED, MC_SHOTS = 101100, 20_000_000


def _np(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))


out = dict(d=d, p=p, delta=delta, budget_s=BUDGET, runs={},
           env=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    pymatching=pymatching.__version__, machine=platform.machine()))
lc = window_walk_logcounts(d, 8)[0]
out["B_prop6"] = {J: residual_bound(lc, d, p, J)[0] for J in range(4)}
tb = json.load(open("results/tight_bound.json"))["7"]
out["tight_bound_d7"] = tb   # distinct-witness bounds (deterministic), for reference
print("Prop 6 bounds:", {k: f"{v:.4e}" for k, v in out["B_prop6"].items()}, flush=True)

for name, J, eps, seed in RUNS:
    rng = np.random.default_rng(seed); ctx = Context(d, p)
    r = certify(d, p, eps=eps, delta=delta, J_fixed=J, budget_s=BUDGET, rng=rng, ctx=ctx)
    r["seed"] = seed; r["name"] = name
    r["level_intervals"] = [[Z * lo, Z * hi] for Z, (lo, hi) in zip(r["Z"], r["lu"])]
    out["runs"][name] = r
    print(f"{name}: J={J} eps={eps} {r['status']} [{r['L']:.5e}, {r['U']:.5e}] rel width {r['rel_width']:.4f} "
          f"B={r['B']:.4e} n={r['n']} pilot={r['pilot_draws']} setup={r['sec_setup']:.1f}s total={r['sec_total']:.1f}s",
          flush=True)
    for nm, iv, est in zip(r["level_names"], r["level_intervals"], r["level_est"]):
        print(f"    {nm}: est {est:.4e}  CI [{iv[0]:.4e}, {iv[1]:.4e}]", flush=True)
    json.dump(out, open("results/exp10_cutoff.json", "w"), indent=1, default=_np)

# cross-checks: R_1 in [L_2, U_2 + B_2] from each J = 2 run, compared with B_1
out["cross_check"] = {}
for name in ("B", "D"):
    r = out["runs"][name]; L2, U2 = r["level_intervals"][2]; B1 = out["B_prop6"][1]; B2 = out["B_prop6"][2]
    cc = dict(L_new=L2, U_new=U2, B_J=B1, B_J1=B2, R_J_lower=L2, R_J_upper=U2 + B2, conf=1 - r["alpha_level"],
              discrepancy=bool(L2 > B1), tightening=B1 / (U2 + B2), tight_bound_R1=tb["J"]["1"]["bounds"][str(p)]["new"])
    out["cross_check"][name] = cc
    print(f"cross-check from {name}: R_1 in [{L2:.4e}, {U2 + B2:.4e}] (conf >= {cc['conf']:.4f}); B_1 = {B1:.4e}; "
          f"discrepancy {cc['discrepancy']}; B_1 / upper = {cc['tightening']:.2f}", flush=True)

# direct MC sanity reference (not certified)
HZ, _, Lg = check_code(d); mt = make_decoder(HZ, Lg); rng = np.random.default_rng(MC_SEED); f = 0; t0 = time.perf_counter()
for _ in range(MC_SHOTS // 200_000):
    x = (rng.random((200_000, d * d)) < p).astype(np.uint8); f += int(fails(x, HZ, Lg, mt).sum())
out["mc"] = dict(seed=MC_SEED, shots=MC_SHOTS, failures=f, P=f / MC_SHOTS, se=np.sqrt(f) / MC_SHOTS, sec=time.perf_counter() - t0)
print(f"MC: {f}/{MC_SHOTS} = {f / MC_SHOTS:.5e} +- {np.sqrt(f) / MC_SHOTS:.1e}", flush=True)
json.dump(out, open("results/exp10_cutoff.json", "w"), indent=1, default=_np)
print("done")

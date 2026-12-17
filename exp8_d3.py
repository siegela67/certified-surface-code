"""Experiment 8a: exhaustive reference at d = 3 (all 2^9 = 512 fault patterns), and coverage of certify() against it.

Same code (surface.py), noise (iid data X, perfect syndrome) and decoder (PyMatching, uniform weights, fails()) as
the paper.  Steps:
  1. decode all 512 patterns -> failing counts F_w by weight -> exact P_L(p) (rational arithmetic);
  2. enumerate simple LB-RB paths by an independent DFS (not PathDP / WindowFamily) and give every failing pattern
     its shortest witness: min |g| over simple paths g with |x ∩ g| >= (|g|+1)/2  (Lemma 1: one must exist);
  3. split P_L exactly into P_min (weight k*), level j (weight > k* if j = 0; shortest witness d + 2j) and the
     residual R_J (shortest witness > d + 2J);  compare with the estimator's own DPs and region tests;
  4. run certify() REPS times per cell, every run with its own seed (unique across all cells) and count how often [L, U] contains the exact P_L.
At d = 3 the simple paths have lengths 3 (8 paths) and 5 (1 path), so J = 0 is the only cutoff with a nonempty
residual; J = 1 is also run (residual and its bound are both 0).
Run:  python exp8_d3.py 500 | tee results/exp8_log_d3.txt   -> results/exp8_d3.json
Fixed-n level checks: seeds 82000 + ip (level 0), 83000 + ip (level 1), 200,000 draws each.
Coverage seeds: 100000 + 1000*cell + r, cell = 4*ip + 2*J + (delta == 0.5) in 0..11, r < REPS <= 1000 (ip = index of p):
  100000-111499 for REPS = 500, unique and disjoint from the fixed-n seeds and from exp8_d5_mc.py (84000-84109).
  (An earlier, superseded run used 81000 + 10000*J + 1000*(delta == 0.5) + 100*ip + r, which reused seeds across p.)
"""
import json, platform, sys, time
from fractions import Fraction
from math import comb
import numpy as np
from surface import check_code, make_decoder, fails
from paths import matching_graph
from multilevel import Context, Level0S, Level1, run_level
from bound import window_walk_logcounts, residual_bound
from certify import certify
import pymatching

d, n, ks = 3, 9, 2
PS = [0.05, 0.1, 0.2]      # sampled share of P_L (levels 0+1): 15%, 28%, 51% -- see 'sampled_share_J1'
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
assert REPS <= 1000
EPS = lambda p, J: 0.2 if (p, J) == (0.2, 0) else 0.1   # at p = 0.2, J = 0: B_0 = 0.058 ~ 2*0.1*P_L, target barely reachable
t_all = time.perf_counter()

# 1. exhaustive decode
HZ, _, Lg = check_code(d); mt = make_decoder(HZ, Lg)
X = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
F = fails(X, HZ, Lg, mt); W = X.sum(1)
Fw = np.bincount(W[F], minlength=n + 1)

def poly(counts, p):
    p = Fraction(p); return sum(int(c) * p**w * (1 - p)**(n - w) for w, c in enumerate(counts))

# 2. independent simple-path DFS
V, edges, LB, RB = matching_graph(d)
adj = [[] for _ in range(V)]
for u, v, q in edges:
    adj[u].append((v, q)); adj[v].append((u, q))
paths = []
def dfs(v, seen, qs):
    if v == RB:
        paths.append(frozenset(qs)); return
    for u, q in adj[v]:
        if u not in seen and u != LB:
            dfs(u, seen | {u}, qs + [q])
dfs(LB, {LB}, [])
paths = sorted(set(paths), key=lambda s: (len(s), sorted(s)))
NL = {}
for g in paths:
    NL[len(g)] = NL.get(len(g), 0) + 1
gm = np.zeros((len(paths), n), np.uint8)
for i, g in enumerate(paths):
    gm[i, list(g)] = 1
glen = gm.sum(1)
hits = X.astype(int) @ gm.T                                   # (512, #paths)
half = hits >= (glen + 1) // 2
wit = np.where(half, glen, 10**9).min(1)                      # shortest witness length (10**9 = none)
assert (wit[F] < 10**9).all(), "Lemma 1 violated"
assert (W[F] >= ks).all() and (wit[F & (W == ks)] == d).all(), "weight-k* failures must be k*-chains (Theorem 2)"

# exact parts as weight-count vectors
def counts(mask):
    return np.bincount(W[mask], minlength=n + 1)
part = {"Pmin": counts(F & (W == ks)),
        "level0": counts(F & (W > ks) & (wit == d)),
        "level1": counts(F & (W > ks) & (wit == d + 2))}
lens = sorted(set(wit[F].tolist()))
assert all(L in (d, d + 2) for L in lens)
part_res = {0: counts(F & (wit > d)), 1: counts(F & (wit > d + 2))}
assert (part["Pmin"] + part["level0"] + part["level1"] == Fw).all()

# cross-checks against the estimator's DPs and region tests
ctx0 = Context(d, PS[0])
A_dp = ctx0.ch.A; A_pathdp = ctx0.dp.A_kstar() if hasattr(ctx0.dp, "A_kstar") else None
m_S = ctx0.ch.count(X); m1, m2 = ctx0.dp.counts(X, ks + 1)
regions_agree = dict(
    chain_vs_wit_d=bool(((m_S > 0) == (wit == d))[F].all()),
    m1_vs_wit_d=bool(((m1 > 0) == (wit == d))[F].all()),
    m2_vs_wit_d2=bool(((m2 > 0) == half[:, glen == d + 2].any(1))[F].all()))
lc = window_walk_logcounts(d, 8)[0]
logcount_N = {int(L): float(np.exp(lc[L])) for L in range(len(lc)) if np.isfinite(lc[L])}

out = dict(d=d, n=n, kstar=ks, Fw=Fw.tolist(), n_failing=int(F.sum()), simple_paths_by_length=NL,
           window_walk_counts=logcount_N, A_exhaustive=int(part["Pmin"][ks]), A_chainDP=A_dp, A_pathDP=A_pathdp,
           regions_agree=regions_agree, part_counts={k: v.tolist() for k, v in part.items()},
           residual_counts={str(J): v.tolist() for J, v in part_res.items()}, cells=[], exact={},
           env=dict(python=platform.python_version(), numpy=np.__version__, pymatching=pymatching.__version__, machine=platform.machine()))
print(json.dumps({k: out[k] for k in ("Fw", "n_failing", "simple_paths_by_length", "window_walk_counts",
                                      "A_exhaustive", "A_chainDP", "A_pathDP", "regions_agree", "part_counts")}), flush=True)

for ip, p in enumerate(PS):
    ctx = Context(d, p)
    ex = {k: float(poly(v, p)) for k, v in part.items()}
    PL = float(poly(Fw, p)); ex["P_L"] = PL
    ex["P_min_formula"] = float(ctx.ch.A * p**ks * (1 - p)**(n - ks))
    for J in (0, 1):
        ex[f"R{J}_exact"] = float(poly(part_res[J], p)); ex[f"B{J}_prop6"] = residual_bound(lc, d, p, J)[0]
    lv0, lv1 = Level0S(ctx), Level1(ctx); ex["Z0"], ex["Z1"] = float(lv0.Z), float(lv1.Z)
    ex["sampled_share_J1"] = (ex["level0"] + ex["level1"]) / PL
    # fixed-n unbiasedness check of each level's importance-sampling estimator (no adaptive stopping)
    NFIX = 200_000
    for name, lv, sd in (("level0", lv0, 82000 + ip), ("level1", lv1, 83000 + ip)):
        y, _ = run_level(ctx, lv, np.random.default_rng(sd), NFIX)
        assert y.max() <= lv.Z * (1 + 1e-9)
        ex[f"{name}_fixedn"] = dict(seed=sd, n=NFIX, mean=float(y.mean()), se=float(y.std(ddof=1) / np.sqrt(NFIX)),
                                    z=float((y.mean() - ex[name]) / (y.std(ddof=1) / np.sqrt(NFIX))))
    out["exact"][str(p)] = ex
    print(f"p={p}: " + json.dumps(ex), flush=True)
    for J in (0, 1):
        for delta in (0.05, 0.5):
            res = []
            for r in range(REPS):
                seed = 100000 + 1000 * (4 * ip + 2 * J + (delta == 0.5)) + r
                o = certify(d, p, eps=EPS(p, J), delta=delta, J_fixed=J, Jmax=1, budget_s=60,
                            rng=np.random.default_rng(seed), ctx=ctx, logcounts=lc)
                res.append(dict(seed=seed, L=o["L"], U=o["U"], P_mid=o["P_mid"], status=o["status"], n=o["n"],
                                level_est=o["level_est"], B=o["B"]))
            inside = np.array([x["L"] <= PL <= x["U"] for x in res])
            lvl_exact = [ex["level0"], ex["level1"]][:J + 1]
            lvl_est = np.array([x["level_est"] for x in res])
            st = {}
            for x in res:
                st[x["status"]] = st.get(x["status"], 0) + 1
            cell = dict(p=p, J=J, delta=delta, eps=EPS(p, J), reps=REPS, nominal=1 - delta, covered=int(inside.sum()),
                        coverage=float(inside.mean()), status=st,
                        median_rel_width=float(np.median([(x["U"] - x["L"]) / x["L"] for x in res])),
                        level_exact=lvl_exact, level_est_mean=lvl_est.mean(0).tolist(),
                        level_est_se=(lvl_est.std(0, ddof=1) / np.sqrt(REPS)).tolist(),
                        B=res[0]["B"], R_exact=ex[f"R{J}_exact"],
                        median_draws=float(np.median([sum(x["n"]) for x in res])),
                        max_mid_rel_err=float(max(abs(x["P_mid"] / PL - 1) for x in res)),
                        runs=res)
            out["cells"].append(cell)
            print(json.dumps({k: v for k, v in cell.items() if k != "runs"}), flush=True)
            json.dump(out, open("results/exp8_d3.json", "w"), indent=1)
seeds = [x["seed"] for c in out["cells"] for x in c["runs"]]
fixed = {e[k]["seed"] for e in out["exact"].values() for k in ("level0_fixedn", "level1_fixedn")}
assert len(set(seeds)) == len(seeds) and not set(seeds) & fixed, "coverage seeds must be unique and disjoint"
out["seed_check"] = dict(runs=len(seeds), distinct=len(set(seeds)), overlap_with_fixed_n=0)
out["sec"] = time.perf_counter() - t_all
json.dump(out, open("results/exp8_d3.json", "w"), indent=1)
print("done", out["sec"])

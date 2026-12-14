"""Experiment 7: matched certified runs, tight references, and the two anchors, on an otherwise idle machine.
Usage: python exp7_certify.py part   (part in matched, ref, anchors)  -> results/exp7_certify_{part}.json
End-to-end times: each replicate builds its own Context and path-count bounds (sec_ctx, sec_logcounts are included in
sec_total).  For d = 21, p = 0.01 the one-off witness-bound sampling time is read from exp7_witness21_J3.json and
reported separately.  Full-precision endpoints are stored (repr), and the anchor endpoints are recomputed from their
components in 60-digit arithmetic to check that the float endpoints are conservative."""
import json, sys, time, platform
import numpy as np, pymatching
from decimal import Decimal, getcontext
from certify import certify

part = sys.argv[1]; getcontext().prec = 60; out = []
env = dict(python=platform.python_version(), numpy=np.__version__, pymatching=pymatching.__version__, machine=platform.machine())
ref5 = {(r["d"], r["p"]): r["est"] for r in json.load(open("results/summary_exp5.json"))}

def witness(J):
    w = json.load(open(f"results/exp7_witness21_J{J}.json")); return w

def exact_check(r):
    """Recompute L and U from the stored components with 60 digits; the float endpoints must lie outside."""
    D = lambda v: Decimal(float(v))                      # exact value of the stored double
    Pmin = D(r["logPmin"]).exp()
    L = Pmin + sum(D(z) * D(l) for z, (l, u) in zip(r["Z"], r["lu"]))
    U = Pmin + sum(D(z) * D(u) for z, (l, u) in zip(r["Z"], r["lu"])) + D(r["B"])
    return dict(L_exact=f"{L:.20e}", U_exact=f"{U:.20e}", float_L_below=bool(D(r["L"]) <= L), float_U_above=bool(D(r["U"]) >= U))

def run(label, seed, **kw):
    r = certify(rng=np.random.default_rng(seed), **kw)
    r.update(label=label, seed=seed, env=env, L_repr=repr(float(r["L"])), U_repr=repr(float(r["U"])))
    key = (r["d"], r["p"])
    if key in ref5:
        r["ref_exp5"] = ref5[key]; r["ref_inside"] = bool(r["L"] <= ref5[key] <= r["U"])
    r.update(exact_check(r))
    r = {k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()}
    r["B_all"] = {str(k): float(v) for k, v in r["B_all"].items()}
    out.append(r); json.dump(out, open(f"results/exp7_certify_{part}.json", "w"), indent=1, default=float)
    print(f"{time.strftime('%H:%M:%S')} {label} seed={seed}: {r['status']} J={r['J']} [{r['L_repr']}, {r['U_repr']}] "
          f"mid {r['P_mid']:.4e} rel width {r['rel_width']:.3f} B/L {r['B_rel_L']:.3g} total {r['sec_total']:.1f}s "
          f"(ctx {r['sec_ctx']:.1f}, counts {r['sec_logcounts']:.1f}, levels {r['sec_level_setup']:.1f}, sampling {r['sec_sampling']:.1f}) "
          f"ref inside {r.get('ref_inside')} conservative {r['float_L_below'] and r['float_U_above']}", flush=True)

if part == "matched":
    for d in (11, 15, 21):
        for rep in range(10):
            run(f"matched d={d} p=0.001", 71000 + 100 * d + rep, d=d, p=0.001, eps=0.1, delta=0.05, Jmax=3, budget_s=1800)
    w = witness(3)
    for rep in range(10):
        run("matched d=21 p=0.01 (witness J=3)", 72100 + rep, d=21, p=0.01, eps=0.1, delta=0.05, Jmax=3, budget_s=1800,
            B_given={3: w["bounds"]["0.01"]["B"]}, delta_B=0.01, J_fixed=3)
elif part == "ref":
    for d in (11, 15, 21):
        run(f"reference eps=0.02 d={d} p=0.001", 73000 + d, d=d, p=0.001, eps=0.02, delta=0.05, Jmax=3, budget_s=2400)
elif part == "anchors":
    for rep in range(3):
        run("anchor d=51 p=0.001 eps=0.05", 74000 + rep, d=51, p=0.001, eps=0.05, delta=0.05, Jmax=3, budget_s=1800)
    w3, w2 = witness(3), witness(2)
    run("anchor d=21 p=0.01 eps=0.05 (witness J=3)", 75000, d=21, p=0.01, eps=0.05, delta=0.05, Jmax=3, budget_s=1800,
        B_given={3: w3["bounds"]["0.01"]["B"]}, delta_B=0.01, J_fixed=3)
    for rep in range(3):
        run("anchor d=21 p=0.005 eps=0.05 (witness J=2)", 75100 + rep, d=21, p=0.005, eps=0.05, delta=0.05, Jmax=3, budget_s=1800,
            B_given={2: w2["bounds"]["0.005"]["B"]}, delta_B=0.01, J_fixed=2)
print("done")

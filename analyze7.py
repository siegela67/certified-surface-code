"""Experiment 7 tables and figure: matched splitting vs certified multilevel, anchors, exact-truth coverage.
-> results/exp7_analysis.txt, results/fig13_exp7_split.png"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results/"; out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
def load(f):
    return json.load(open(R + f)) if os.path.exists(R + f) else []

ref = {}
for r in load("exp7_certify_ref.json"):
    ref[(r["d"], r["p"])] = (r["L"], r["U"])
# d = 21, p = 0.01: the tightest certified interval available is the witness-bound one (eps = 0.05 attempt, or matched runs)
anch = load("exp7_certify_anchors.json"); matched = load("exp7_certify_matched.json")
# d = 21, p = 0.01: no Prop-6 reference is possible; use the tightest witness-bound certified interval available
c21 = [r for r in anch if r["d"] == 21 and r["p"] == 0.01] or [r for r in matched if r["d"] == 21 and r["p"] == 0.01]
if c21:
    best = min(c21, key=lambda r: r["U"] - r["L"]); ref[(21, 0.01)] = (best["L"], best["U"])
calib = {(r["d"], r["p"], r["steps"]): r for r in load("exp7_split_calib.json")}

say("== Splitting / MCMC (splitting.py): 10 independent replicates per row; K = 128 chains, p0 = 0.06 ==")
say("cell | steps/level | ladder levels | mean est | rel SD | mean/ref mid | runs within ±10% of ref mid | ref interval | "
    "median sec/run (loaded) | solo sec/run | median max R-hat | single-run 95% half-width (1.96 SD) | runs needed for ±10% (spread only)")
rows = {}
for f in sorted(os.listdir(R)):
    if not (f.startswith("exp7_split_") and f.endswith(".json")) or "calib" in f:
        continue
    for o in json.load(open(R + f)):
        rows.setdefault((o["d"], o["p"], o["steps"]), []).append(o)
fig_data = {}
for (d, p, steps), rs in sorted(rows.items()):
    e = np.array([o["est"] for o in rs]); t = np.array([o["sec_total"] for o in rs]); rh = np.array([o["max_rhat"] for o in rs])
    if (d, p) in ref:
        L, U = ref[(d, p)]; mid = (L + U) / 2; rtxt = f"[{L:.4g}, {U:.4g}]"
    else:
        mid = None; rtxt = "-"
    sd = e.std(ddof=1) / e.mean()
    within = f"{int(np.sum(np.abs(e / mid - 1) <= 0.1))}/{len(e)}" if mid else "-"
    ratio = f"{e.mean() / mid:.3f}" if mid else "-"
    need = (1.96 * sd / 0.1) ** 2
    c = calib.get((d, p, steps)); solo = f"{c['sec_total']:.1f}" if c else "-"
    say(f"d={d} p={p} | {steps} | {rs[0]['levels']} | {e.mean():.4e} | {sd:.3f} | {ratio} | {within} | {rtxt} | {np.median(t):.1f} | {solo} | "
        f"{np.median(rh):.2f} | {1.96 * sd:.3f} | {max(1.0, need):.1f}")
    fig_data.setdefault((d, p), []).append((steps, e / (mid or e.mean()), c["sec_total"] if c else np.median(t)))

say("\n== Certified multilevel, matched cells (eps = 0.1, delta = 0.05; end-to-end incl. Context, path counts, level DPs) ==")
by = {}
for r in matched:
    by.setdefault(r["label"], []).append(r)
for lab, rs in by.items():
    t = np.array([r["sec_total"] for r in rs]); w = np.array([r["rel_width"] for r in rs])
    st = {}; [st.__setitem__(r["status"], st.get(r["status"], 0) + 1) for r in rs]
    key = (rs[0]["d"], rs[0]["p"])
    inside = (f"{sum(ref[key][0] <= (r['L'] + r['U']) / 2 <= ref[key][1] for r in rs)}/{len(rs)} midpoints in ref; "
              f"{sum(r['L'] <= ref[key][1] and ref[key][0] <= r['U'] for r in rs)}/{len(rs)} overlap ref") if key in ref else ""
    say(f"{lab}: {st}; median rel width {np.median(w):.3f}; median time {np.median(t):.2f}s (max {t.max():.2f}); "
        f"setup share {np.median([(r['sec_ctx'] + r['sec_logcounts'] + r['sec_level_setup']) / r['sec_total'] for r in rs]):.2f}; "
        f"J {sorted({r['J'] for r in rs})}; midpoint rel SD {np.std([r['P_mid'] for r in rs]) / np.mean([r['P_mid'] for r in rs]):.3f}; {inside}")

say("\n== Anchors ==")
for r in anch:
    say(f"{r['label']} seed={r['seed']}: {r['status']}, J={r['J']}, L={r['L_repr']}, U={r['U_repr']}, mid={r['P_mid']:.5e}, "
        f"rel width {r['rel_width']:.4f}, B/L {r['B_rel_L']:.4f}, delta={r['delta']} (levels {r['delta'] - r['delta_B']}, residual {r['delta_B']}), "
        f"n={r['n']}, total {r['sec_total']:.1f}s = ctx {r['sec_ctx']:.1f} + counts {r['sec_logcounts']:.1f} + level DPs {r['sec_level_setup']:.1f} "
        f"+ pilot/other {r['sec_setup'] - r['sec_ctx'] - r['sec_logcounts']:.1f} + sampling {r['sec_sampling']:.1f}; "
        f"exact-arith L {r['L_exact']} U {r['U_exact']} conservative {r['float_L_below'] and r['float_U_above']}; ref inside {r.get('ref_inside')}")
for J in (2, 3):
    w = load(f"exp7_witness21_J{J}.json")
    if w:
        say(f"witness bound d=21 J={J} (L={w['L']}, M={w['M']}, seed {w['seed']}, delta_B {w['delta_B']}): C_hat {w['C_hat']:.4g}, C_up {w['C_up']:.4g}; "
            f"time {w['sec_total']:.0f}s (window DP {w['sec_window_dp']:.0f}s, draws {w['sec_witness_draws']:.0f}s); "
            + "; ".join(f"p={p}: B={b['B']:.4g} (sampled {b['sampled']:.3g}, tail {b['tail']:.3g})" for p, b in w["bounds"].items()))

say("\n== Coverage against exact P_L, d = 5 ==")
for r in load("exp7_coverage5.json"):
    say(f"p={r['p']} delta={r['delta']}: coverage {r['coverage']:.3f} ({r['misses']} misses / {r['reps']}), median rel width {r['median_rel_width']:.3f}, "
        f"midpoint rel error median {r['median_mid_rel_err']:.4f}, max {r['max_mid_rel_err']:.4f}")
open(R + "exp7_analysis.txt", "w").write("\n".join(out) + "\n")

if fig_data:
    cells = sorted(fig_data); fig, axs = plt.subplots(1, len(cells), figsize=(4 * len(cells), 3.6), sharey=False)
    axs = np.atleast_1d(axs)
    for ax, key in zip(axs, cells):
        d, p = key
        for steps, r, t in sorted(fig_data[key]):
            ax.scatter(np.full(len(r), t), r, s=16, color="#2a78d6", alpha=0.7, zorder=3)
            ax.errorbar(t, r.mean(), yerr=1.96 * r.std(ddof=1) / np.sqrt(len(r)), fmt="o", color="#0b3a75", ms=6, capsize=3, zorder=4)
            ax.annotate(f"{steps // 1000}k", (t, r.max()), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#555")
        ax.axhspan(0.9, 1.1, color="#e8a23a", alpha=0.18, lw=0, label="±10% of reference")
        if key in ref:
            L, U = ref[key]; m = (L + U) / 2; ax.axhspan(L / m, U / m, color="#888", alpha=0.35, lw=0, label="certified reference")
        mt = [r for r in matched if (r["d"], r["p"]) == key]
        if mt:
            tm = np.median([r["sec_total"] for r in mt]); ax.axvline(tm, color="#2b9348", lw=1.5, ls="--", label="certified ±10%: median end-to-end time")
            if key == (21, 0.01):
                tw = load("exp7_witness21_J3.json")["sec_total"]
                ax.axvline(tm + tw, color="#2b9348", lw=1.5, ls=":", label="… plus one-off witness-bound sampling")
                ax.annotate("+ witness\nbound", (tm + tw, 0.62), fontsize=7, color="#2b9348", ha="right", xytext=(-3, 0), textcoords="offset points")
        ax.axhline(1, color="#444", lw=0.8)
        ax.set_xscale("log"); ax.set_xlim(0.08, 5000); ax.set_title(f"d = {d}, p = {p}", fontsize=10); ax.set_xlabel("seconds per run (quiet machine)")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("splitting estimate / reference")
    h, l = axs[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Splitting/MCMC replicates (dots; labels = steps per ladder level) vs. certified multilevel time to ±10% (green)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(R + "fig13_exp7_split.png", dpi=150)

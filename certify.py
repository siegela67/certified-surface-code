"""Certified multilevel estimator (review of Exp 5, §5): given a target relative accuracy eps and confidence 1 - delta,
return P_hat and an interval [L, U] with  P(L <= P_L <= U) >= 1 - delta.

  P_L = P_min + sum_{j=0..J} P_j + R_J,   P_min exact,   0 <= R_J <= B_J  (Proposition 6, deterministic),
  level j: i.i.d. Y in [0, Z_j], E Y = P_j  (Proposition 5)  ->  BettingCS on Y / Z_j at level delta / (J + 1).
  L = P_min + sum Z_j l_j,   U = P_min + sum Z_j u_j + B_J.

The confidence sequences are valid uniformly in time, so the data-dependent allocation and stopping below keep the
guarantee (each level's stream is i.i.d.; a union bound over the J + 1 levels).
J is chosen from an independent pilot: the smallest J <= Jmax with B_J <= eps * P_pilot / 2, or fixed by J_fixed.
  Post-selection (Experiment 7 audit): if the B_J come from statistical bounds (B_given, delta_B), selecting J among
  them needs either simultaneous validity of all candidate B_J at total level delta_B, or J fixed before the B_J are
  sampled.  certify() therefore refuses a pilot choice of J when B_given is statistical: pass J_fixed.
Confidence budget: the levels share delta - delta_B equally (alpha_j = (delta - delta_B)/(J+1)); delta_B goes to the
  residual bound.  Total failure probability <= delta.
Stopping rule: (U - L) <= 2 eps L, evaluated on unrounded endpoints.  On the coverage event the midpoint
  P_mid = (L+U)/2 then satisfies |P_mid - P_L| <= (U-L)/2 <= eps L <= eps P_L: relative error <= eps.  P_mid is the
  reported estimate; the plug-in P_hat (no residual) is kept for reference only.
Refusal: the target needs B_J <= U - L <= 2 eps L <= 2 eps P_L <= 2 eps U, so if B_J > 2 eps U it is unreachable on the
  coverage event and we stop ("residual bound too large for eps").  (Exp 6 stopped earlier, at B_J > eps L.)
  Otherwise sampling continues until the target is met or the time budget runs out (the interval is valid either way).
Numerics: endpoints are float64 sums of a few positive terms (relative rounding < 1e-14); they are widened outward by a
  relative 1e-12.  The betting endpoints are rounded outward to the grid (ci.py).
"""
import time
import numpy as np
from multilevel import Context, Level0S, Level1, LevelPath, run_level
from bound import window_walk_logcounts, residual_bound
from ci import BettingCS


def certify(d, p, eps=0.1, delta=0.05, Jmax=3, budget_s=600, rng=None, ctx=None, logcounts=None, verbose=False,
            n0=32, pilot=64, B_given=None, delta_B=0.0, J_fixed=None):
    """B_given: optional {J: bound on R_J} replacing Proposition 6, e.g. the statistical witness bound
    (stat_bound.py) that holds with probability >= 1 - delta_B; the levels then share delta - delta_B."""
    rng = rng or np.random.default_rng()
    assert 0 <= delta_B < delta
    if B_given and delta_B > 0 and J_fixed is None:
        raise ValueError("statistical residual bounds: fix J in advance (J_fixed) to avoid post-selection")
    t_start = time.perf_counter()
    ctx = ctx or Context(d, p)
    t_ctx = time.perf_counter() - t_start; t0 = time.perf_counter()
    lc = logcounts if logcounts is not None else window_walk_logcounts(d, 6 if d > 21 else 8)[0]
    t_lc = time.perf_counter() - t0
    B = {J: residual_bound(lc, d, p, J)[0] for J in range(0, Jmax + 1)}   # J = 0 only via J_fixed
    if B_given:
        B.update({J: min(B[J], v) for J, v in B_given.items()})
    # pilot (discarded afterwards): a rough P_L to choose J
    y0, _ = run_level(ctx, Level0S(ctx), rng, pilot); y1, _ = run_level(ctx, Level1(ctx), rng, pilot)
    P_pilot = ctx.Pmin + y0.mean() + y1.mean()
    J = J_fixed if J_fixed is not None else next((J for J in range(1, Jmax + 1) if B[J] <= 0.5 * eps * P_pilot), Jmax)   # half of eps for sampling
    t0 = time.perf_counter()
    levels = [Level0S(ctx), Level1(ctx)][:J + 1] + [LevelPath(ctx, b) for b in range(2, J + 1)]
    t_levels = time.perf_counter() - t0
    a = (delta - delta_B) / len(levels)
    cs = [BettingCS(a) for _ in levels]; cost = np.zeros(len(levels)); n = np.zeros(len(levels), int)
    setup = time.perf_counter() - t_start

    def draw(j, m):
        y, s = run_level(ctx, levels[j], rng, m, chunk=min(m, 2000))
        x = y / levels[j].Z
        assert x.max(initial=0) <= 1 + 1e-9
        cs[j].update(np.minimum(x, 1.0)); cost[j] += s; n[j] += m

    def bounds():
        lu = np.array([c.interval() for c in cs]); Z = np.array([lv.Z for lv in levels])
        Lw = (ctx.Pmin + (Z * lu[:, 0]).sum()) * (1 - 1e-12); Uw = (ctx.Pmin + (Z * lu[:, 1]).sum() + B[J]) * (1 + 1e-12)
        Ph = ctx.Pmin + (Z * np.array([c.mean for c in cs])).sum()
        return Lw, Uw, Ph, Z * (lu[:, 1] - lu[:, 0])

    for j in range(len(levels)):
        draw(j, n0)
    status = "certified"
    while True:
        Lw, Uw, Ph, W = bounds()
        if Uw - Lw <= 2 * eps * Lw:
            break
        if time.perf_counter() - t_start > budget_s:
            status = "budget exhausted"; break
        if B[J] > 2 * eps * Uw:
            status = "residual bound too large for eps"   # unreachable on the coverage event; stop early
            break
        c = cost / n                                         # seconds per sample so far
        j = int(np.argmax(W / (n * c)))                      # width reduction per second ~ W_j / (2 n_j c_j)
        draw(j, max(n0, n[j] // 2))
        if verbose:
            print(f"  n={n.tolist()} L={Lw:.4e} U={Uw:.4e} rel width {(Uw - Lw) / Lw:.3f}", flush=True)
    Lw, Uw, Ph, W = bounds()
    return dict(d=d, p=p, eps=eps, delta=delta, delta_B=delta_B, alpha_level=a, J=J, J_fixed=J_fixed, status=status,
                P_mid=(Lw + Uw) / 2, P_hat=Ph, L=Lw, U=Uw,
                rel_width=(Uw - Lw) / Lw, B=B[J], B_rel_L=B[J] / Lw, Pmin=ctx.Pmin,
                n=n.tolist(), level_names=[lv.name for lv in levels], level_width=W.tolist(),
                sec_sampling=float(cost.sum()), sec_total=time.perf_counter() - t_start, sec_setup=setup,
                sec_ctx=t_ctx, sec_logcounts=t_lc, sec_level_setup=t_levels,
                P_pilot=P_pilot, B_all=B, logPmin=float(ctx.logPmin), A=float(ctx.ch.A),
                Z=[float(lv.Z) for lv in levels], level_est=[float(lv.Z * c.mean) for lv, c in zip(levels, cs)], pilot_draws=2 * pilot, lu=[list(map(float, c.interval())) for c in cs])

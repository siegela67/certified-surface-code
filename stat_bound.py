"""Statistical upper bound on the residual R_J from distinct witness subsets (review of Exp 5, §7), usable at large d.

For a length L = d+2b (b > J) let t = (L+1)/2 and let C_{L,J} be the number of distinct t-subsets S that lie on some
simple length-L path and contain no event of levels 0..J.  Then (tight_bound.py)
    R_J <= sum_{L in Ls} C_{L,J} p^t  +  sum_{L > max Ls} N_L P(Bin(L,p) >= (L+1)/2).
C_{L,J} cannot be enumerated at large d, but it is an expectation over a uniform (path, subset) pair:
    C_{L,J} = N_L C(L,t) E[ 1{S uncovered} / mult(S) ],   mult(S) = # length-L paths containing S,
and mult(S) is one window-DP count: the paths with >= t faulty edges when exactly S is faulty.
The summand lies in [0, 1], so a betting confidence bound gives  P(C_{L,J} <= C^+) >= 1 - delta_L.
The resulting bound on R_J is statistical (holds with probability >= 1 - delta), not deterministic.
"""
from math import comb, log
import numpy as np
from scipy.stats import binom
from scipy.special import logsumexp
from ci import BettingCS
from bound import log_tail


def witness_draws(ctx, J, b, rng, M, chunk=200):
    """M i.i.d. draws of 1{S uncovered by levels 0..J} / mult(S) for (path, t-subset) uniform at length d+2b."""
    wf = ctx.wf(b); L = wf.L; t = (L + 1) // 2; out = []
    for i in range(0, M, chunk):
        B = min(chunk, M - i)
        P = wf.sample(rng, B)                                         # (B, L) uniform simple paths
        sel = rng.random(P.shape).argsort(1) < t                      # uniform t-subset of each path
        x = np.zeros((B, ctx.n), np.uint8)
        rows = np.repeat(np.arange(B), t); x[rows, P[sel].reshape(B, t).ravel()] = 1
        mult = wf.count(x, t)
        unc = ctx.ch.count(x) == 0
        if J >= 1:
            m1, m2 = ctx.dp.counts(x, ctx.ks + 1); unc &= (m1 == 0) & (m2 == 0)
        for j in range(2, J + 1):
            unc &= ctx.wf(j).count(x, ctx.ks + j) == 0
        assert (mult >= 1).all()
        out.append(np.where(unc, 1.0 / mult, 0.0))
    return np.concatenate(out)


def stat_residual_bound(ctx, J, p, logN_tail, rng, M=2000, nlen=1, delta=0.01, chunk=200):
    """Upper bound on R_J holding with probability >= 1 - delta.
    nlen lengths d+2J+2, ..., d+2J+2nlen are estimated by sampling; longer ones use logN_tail (log path-count bounds).
    Returns (bound, details)."""
    d = ctx.d; det = []; total = 0.0
    for k in range(nlen):
        b = J + 1 + k; L = d + 2 * b; t = (L + 1) // 2
        v = witness_draws(ctx, J, b, rng, M, chunk)
        cs = BettingCS(delta / nlen).update(v); lo, hi = cs.interval()
        scale = float(ctx.wf(b).N_exact) * comb(L, t)
        C_hat, C_hi = scale * v.mean(), scale * hi
        term = C_hi * p ** t
        det.append(dict(L=L, t=t, N=float(ctx.wf(b).N_exact), C_hat=C_hat, C_upper=C_hi, overlap=scale / max(C_hat, 1e-300),
                        nonzero=float((v > 0).mean()), M=M, term=term,
                        old_term=float(np.exp(np.log(float(ctx.wf(b).N_exact)) + log_tail(L, p)))))
        total += term
    Lrest = np.arange(d + 2 * (J + 1 + nlen), len(logN_tail), 2)
    tail = [logN_tail[L] + log_tail(L, p) for L in Lrest]
    tail = [x for x in tail if np.isfinite(x)]
    rest = float(np.exp(logsumexp(tail))) if tail else 0.0
    return total + rest, dict(sampled=det, tail=rest)

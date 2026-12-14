"""Finite-sample confidence intervals for means of bounded variables (review of Exp 5, §5 and §11).

Each multilevel level j produces i.i.d. samples Y in [0, Z_j] with mean P_j (Proposition 5).
We work with X = Y / Z_j in [0, 1].

BettingCS: the hedged-capital confidence sequence of Waudby-Smith & Ramdas (JRSS-B 2024, Thm 3), with their
predictable plug-in bets. It is valid uniformly over time, P(exists t: mu not in C_t) <= alpha, so it stays valid
under any data-dependent stopping rule, which is what the adaptive algorithm (certify.py) needs.
The set {m : K_t(m) < 1/alpha} is evaluated on a fixed grid of m (dense in log scale near 0, linear elsewhere);
the reported endpoints are the outermost grid points not rejected, which is conservative by one grid step.

Also: Maurer-Pontil empirical Bernstein (fixed n) and the Gaussian interval, for comparison only.
"""
import numpy as np


def _grid(G=4000):
    g = np.unique(np.concatenate([np.logspace(-12, 0, G), np.linspace(0, 1, G // 4)]))
    return g


class BettingCS:
    def __init__(self, alpha, c=0.5, grid=None, n_fixed=None):
        # n_fixed: if the sample size is fixed in advance, use the fixed-n bets of WSR (Remark 3), which give
        # a tighter interval valid at time n only (not under optional stopping).
        self.alpha, self.c, self.n_fixed = alpha, c, n_fixed
        self.m = _grid() if grid is None else grid
        self.logKp = np.zeros_like(self.m); self.logKm = np.zeros_like(self.m)
        self.t = 0; self.S = 0.0; self.V = 0.25; self.mu_hat = 0.5   # mu_hat_0 = 1/2, sigma2_0 = 1/4 (paper's priors)
        self.alive = np.ones_like(self.m, bool)                     # running intersection
        self.sum = 0.0

    def update(self, x):
        x = np.asarray(x, float)
        assert x.min(initial=0) >= -1e-12 and x.max(initial=0) <= 1 + 1e-12, "data must lie in [0, 1]"
        la2 = np.log(2 / self.alpha)
        for xi in x:   # sequential: bets must be predictable
            t = self.t + 1
            sig2 = self.V / t                                    # sigma_hat^2_{t-1}
            lam = (np.sqrt(2 * la2 / (sig2 * self.n_fixed)) if self.n_fixed
                   else np.sqrt(2 * la2 / (sig2 * t * np.log(1 + t))))
            lp = np.minimum(lam, self.c / np.maximum(self.m, 1e-300))
            lm = np.minimum(lam, self.c / np.maximum(1 - self.m, 1e-300))
            self.logKp += np.log1p(lp * (xi - self.m))
            self.logKm += np.log1p(-lm * (xi - self.m))
            # update the plug-in mean and variance (after betting)
            self.S += xi; mu_t = (0.5 + self.S) / (t + 1)
            self.V += (xi - mu_t) ** 2
            self.t = t; self.sum += xi
        K = np.logaddexp(self.logKp, self.logKm) + np.log(0.5)
        self.alive &= K < np.log(1 / self.alpha)
        return self

    def interval(self):
        a = np.nonzero(self.alive)[0]
        if len(a) == 0:          # can only happen with probability <= alpha; return the point estimate
            mu = self.sum / max(self.t, 1); return mu, mu
        lo = self.m[a[0] - 1] if a[0] > 0 else 0.0
        hi = self.m[a[-1] + 1] if a[-1] + 1 < len(self.m) else 1.0
        return float(lo), float(hi)

    @property
    def mean(self):
        return self.sum / max(self.t, 1)


def betting_interval(x, alpha):
    """Fixed-n hedged betting confidence interval."""
    return BettingCS(alpha, n_fixed=len(x)).update(x).interval()


def eb_maurer_pontil(x, alpha):
    """Two-sided fixed-n empirical Bernstein interval for a mean in [0, 1] (Maurer & Pontil 2009, Thm 4)."""
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return 0.0, 1.0
    L = np.log(4 / alpha); v = x.var(ddof=1)
    w = np.sqrt(2 * v * L / n) + 7 * L / (3 * (n - 1))
    return max(0.0, x.mean() - w), min(1.0, x.mean() + w)


def gaussian(x, alpha):
    from scipy.stats import norm
    x = np.asarray(x, float); n = len(x); s = x.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    z = norm.isf(alpha / 2)
    return x.mean() - z * s, x.mean() + z * s

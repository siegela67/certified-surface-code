"""Experiment 4 proposals. Every proposal is a defensive mixture  q = a0 U + (1 - a0) q_paths,
U = independent flips at rate u on every qubit. weight(x) returns pi_p(x) / q(x).

A  BernMix([min])        Bernoulli rate k*/d on one uniformly chosen min path, p elsewhere (= Experiment 3, via DP)
B  BernMix([min, d+2])   + Bernoulli rate (k*+1)/(d+2) on one uniformly chosen length-(d+2) path
C  CondMix([min])        pi conditioned on E_g = {>= k* faults on g}, g ~ b_g          (review §4; w = B/m(x))
D  CondMix([min, d+2])   + E_g = {>= k*+1 faults on g} for length-(d+2) paths
E  P_min exact + CondMix residual: min-path events intersected with {|x| >= k*+1}; estimates P_L - P_min
"""
import numpy as np
from scipy.stats import binom
from pathdp import PathDP

class Base:
    def __init__(self, dp, p, a0, u):
        self.dp, self.p, self.a0, self.u = dp, p, a0, u
        self.d = dp.d; self.n = dp.d ** 2; self.ks = (dp.d + 1) // 2

    def log_u_over_pi(self, x):
        k = x.sum(1).astype(float); n, p, u = self.n, self.p, self.u
        return k * np.log(u / p) + (n - k) * np.log((1 - u) / (1 - p))

    def _place(self, rng, paths, K, out):
        """Put K[i] faults uniformly on paths[i] (rows of qubit indices)."""
        r = rng.random(paths.shape).argsort(1)
        sel = r < K[:, None]
        rows = np.repeat(np.arange(len(K)), paths.shape[1])[sel.ravel()]
        out[rows, paths[sel]] = 1

    def sample(self, rng, B):
        x = (rng.random((B, self.n)) < self.p).astype(np.uint8)     # background at p
        dfn = rng.random(B) < self.a0
        x[dfn] = (rng.random((dfn.sum(), self.n)) < self.u)
        idx = np.nonzero(~dfn)[0]
        if len(idx):
            self._sample_paths(rng, x, idx)
        return x

class BernMix(Base):
    def __init__(self, dp, p, fams, betas, a0=0.1, u=None):
        super().__init__(dp, p, a0, u if u is not None else ((dp.d + 1) // 2) / dp.d ** 2)
        self.fams, self.betas = fams, np.array(betas, float)
        self.rates = {"min": self.ks / self.d, "d2": (self.ks + 1) / (self.d + 2)}

    def _sample_paths(self, rng, x, idx):
        f = rng.choice(len(self.fams), size=len(idx), p=self.betas / self.betas.sum())
        for j, fam in enumerate(self.fams):
            rows = idx[f == j]
            if not len(rows):
                continue
            P = self.dp.sample_min(rng, len(rows)) if fam == "min" else self.dp.sample_d2(rng, len(rows))
            a = self.rates[fam]
            on = (rng.random(P.shape) < a).astype(np.uint8)
            x[np.repeat(rows, P.shape[1]), P.ravel()] = on.ravel()    # on-path qubits redrawn at rate a

    def weight(self, x):
        mix = np.zeros(len(x))
        bn = self.betas / self.betas.sum()
        for j, fam in enumerate(self.fams):
            a = self.rates[fam]; r, s = a / self.p, (1 - a) / (1 - self.p)
            S1, S2 = self.dp.scalar_sums(x, r, s)
            mix += bn[j] * ((S1 / self.dp.J1) if fam == "min" else (S2 / self.dp.J2))
        return 1.0 / (self.a0 * np.exp(self.log_u_over_pi(x)) + (1 - self.a0) * mix)

class CondMix(Base):
    """pi conditioned on the union of path events; residual=True gives Method E's residual sampler."""
    def __init__(self, dp, p, fams, a0=0.1, u=None, residual=False):
        ks = (dp.d + 1) // 2
        super().__init__(dp, p, a0, u if u is not None else (ks + residual) / dp.d ** 2)
        self.fams, self.residual = fams, residual
        d, n = self.d, self.n
        self.L = {"min": d, "d2": d + 2}; self.T = {"min": ks, "d2": ks + 1}
        self.b = {}
        for f in fams:
            if f == "min" and residual:
                self.p_hi = binom.sf(ks, d, p)                         # P(K >= k*+1)
                self.p_eq = binom.pmf(ks, d, p) * (1 - (1 - p) ** (n - d))
                self.b[f] = self.p_hi + self.p_eq
            else:
                self.b[f] = binom.sf(self.T[f] - 1, self.L[f], p)
        self.J = {"min": dp.J1, "d2": dp.J2}
        self.Bsum = sum(self.J[f] * self.b[f] for f in fams)
        self.famp = np.array([self.J[f] * self.b[f] for f in fams]) / self.Bsum
        self.ktab = {f: self._trunc_table(self.L[f], self.T[f]) for f in fams}

    def _trunc_table(self, L, T):
        ks = np.arange(T, L + 1); w = binom.pmf(ks, L, self.p)
        return ks, np.cumsum(w / w.sum())

    def _draw_K(self, rng, f, N):
        ks, cdf = self.ktab[f]
        return ks[np.minimum(np.searchsorted(cdf, rng.random(N)), len(ks) - 1)]

    def _sample_paths(self, rng, x, idx):
        f = rng.choice(len(self.fams), size=len(idx), p=self.famp)
        for j, fam in enumerate(self.fams):
            rows = idx[f == j]
            if not len(rows):
                continue
            P = self.dp.sample_min(rng, len(rows)) if fam == "min" else self.dp.sample_d2(rng, len(rows))
            x[np.repeat(rows, P.shape[1]), P.ravel()] = 0                 # clear path, refill with K faults
            if fam == "min" and self.residual:
                hi = rng.random(len(rows)) < self.p_hi / self.b[fam]
                K = np.where(hi, 0, self.ks)
                if hi.any():
                    ks, cdf = self._trunc_table(self.d, self.ks + 1)
                    K[hi] = ks[np.minimum(np.searchsorted(cdf, rng.random(hi.sum())), len(ks) - 1)]
                self._place(rng, P, K, x_view(x, rows))
                # rows with K = k*: off-path must contain >= 1 fault: redraw off-path conditioned on Koff >= 1
                lo = rows[~hi]
                if len(lo):
                    self._force_offpath(rng, x, lo, P[~hi])
            else:
                K = self._draw_K(rng, fam, len(rows))
                self._place(rng, P, K, x_view(x, rows))

    def _force_offpath(self, rng, x, rows, P):
        n, d, p = self.n, self.d, self.p
        no = n - d
        kk = np.arange(1, no + 1); w = binom.pmf(kk, no, p); cdf = np.cumsum(w / w.sum())
        Koff = kk[np.minimum(np.searchsorted(cdf, rng.random(len(rows))), no - 1)]
        mask = np.ones((len(rows), n), bool); mask[np.repeat(np.arange(len(rows)), d), P.ravel()] = False
        off = np.nonzero(mask)[1].reshape(len(rows), no)
        onpath = x[rows][np.repeat(np.arange(len(rows)), d), P.ravel()].reshape(len(rows), d)
        new = np.zeros((len(rows), n), np.uint8)
        self._place(rng, off, Koff, new)
        new[np.repeat(np.arange(len(rows)), d), P.ravel()] = onpath.ravel()
        x[rows] = new

    def m(self, x):
        m1, m2 = self.dp.counts(x, self.ks + 1)
        tot = np.zeros(len(x))
        if "min" in self.fams:
            tot += m1
        if "d2" in self.fams:
            tot += m2
        if self.residual:
            tot *= (x.sum(1) >= self.ks + 1)
        return tot

    def weight(self, x):
        return 1.0 / (self.a0 * np.exp(self.log_u_over_pi(x)) + (1 - self.a0) * self.m(x) / self.Bsum)

class x_view:
    """Write-through view of selected rows of x, so _place can index it like an array."""
    def __init__(self, x, rows):
        self.x, self.rows = x, rows
    def __setitem__(self, key, val):
        r, c = key
        self.x[self.rows[r], c] = val

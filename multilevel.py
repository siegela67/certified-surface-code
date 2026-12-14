"""Experiment 5: multilevel (covered / residual) estimator, review §4.

  P_L = P_min + P0' + P1 + R1
    P_min = A p^k* (1-p)^(n-k*)                          exact (Theorem 2)
    P0'   = Pr(F, X in U0, |X| > k*)        U0 = {some k*-chain faulty}  = {m1 > 0}
    P1    = Pr(F, X in U1 \\ U0)            U1 \\ U0 = {m1 = 0, m2 > 0}
    R1    = Pr(F, X not in U1)              (Theorem 3: needs >= k*+2 faults and a path of length >= d+4)

Each level has its own proposal whose support contains the level's region, so there is no defensive component
and no blind spot:
  level 0, "S" (review §6)  q0 = pi * m_S(x) 1{|x|>k*} / Z0,     Z0 = A p^k* (1 - (1-p)^(n-k*)),   w = Z0 / m_S
  level 0, "P" (paths)      q0 = pi * m1'(x) / Z0P,               Z0P = J1 (P(K>=k*+1) + P(K=k*)(1-(1-p)^(n-d)))
  level 1                   q1 = pi * m2(x) / Z1,                 Z1 = J2 P(Bin(d+2,p) >= k*+1),     w = Z1 / m2
  residual                  Method B (full support), integrand restricted to {m1 = 0, m2 = 0}
Levels 0 and 1 have weights bounded by Z0 (resp. Z1) because m >= 1 on their support: their relative variance is
at most Z/P_level - 1, a guarantee rather than an empirical observation.
"""
import time
import numpy as np
from scipy.stats import binom
from surface import check_code, make_decoder, fails
from pathdp import PathDP
from chains import ChainDP
from proposals import BernMix, CondMix


class Level0S:
    name = "level0 S"
    def __init__(self, ctx):
        self.c = ctx; d, n, p, ks = ctx.d, ctx.n, ctx.p, ctx.ks
        self.no = n - ks
        kk = np.arange(1, self.no + 1); pk = binom.pmf(kk, self.no, p)
        self.kk, self.cdf = kk, np.cumsum(pk / pk.sum())
        self.Z = ctx.ch.A * p**ks * -np.expm1(self.no * np.log1p(-p))

    def sample(self, rng, B):
        n = self.c.n
        S = self.c.ch.sample(rng, B)
        K = self.kk[np.minimum(np.searchsorted(self.cdf, rng.random(B)), len(self.kk) - 1)]
        mask = np.ones((B, n), bool); mask[np.repeat(np.arange(B), S.shape[1]), S.ravel()] = False
        off = np.nonzero(mask)[1].reshape(B, self.no)
        sel = rng.random((B, self.no)).argsort(1) < K[:, None]
        x = np.zeros((B, n), np.uint8)
        x[np.repeat(np.arange(B), self.no)[sel.ravel()], off[sel]] = 1
        x[np.repeat(np.arange(B), S.shape[1]), S.ravel()] = 1
        return x

    def y(self, x, F):
        out = np.zeros(len(x)); F = F & (x.sum(1) > self.c.ks)     # integrand F 1{U0} 1{|x|>k*}
        if F.any():
            m = self.c.ch.count(x[F])
            out[F] = np.where(m > 0, self.Z / np.maximum(m, 1), 0.0)
        return out


class Level0P:
    name = "level0 P"
    def __init__(self, ctx):
        self.c = ctx
        self.pr = CondMix(ctx.dp, ctx.p, ["min"], a0=0.0, residual=True)
        self.Z = self.pr.Bsum

    def sample(self, rng, B):
        return self.pr.sample(rng, B)

    def y(self, x, F):
        out = np.zeros(len(x)); F = F & (x.sum(1) > self.c.ks)
        if F.any():
            m1, _ = self.c.dp.counts(x[F], self.c.ks + 1)
            out[F] = np.where(m1 > 0, self.Z / np.maximum(m1, 1), 0.0)
        return out


class Level1:
    name = "level1"
    def __init__(self, ctx):
        self.c = ctx
        self.pr = CondMix(ctx.dp, ctx.p, ["d2"], a0=0.0)
        self.Z = self.pr.Bsum

    def sample(self, rng, B):
        return self.pr.sample(rng, B)

    def y(self, x, F):
        out = np.zeros(len(x))
        if F.any():
            m1, m2 = self.c.dp.counts(x[F], self.c.ks + 1)
            out[F] = np.where((m1 == 0) & (m2 > 0), self.Z / np.maximum(m2, 1), 0.0)
        return out


class Residual:
    name = "residual"
    def __init__(self, ctx):
        self.c = ctx
        self.pr = BernMix(ctx.dp, ctx.p, ["min", "d2"], [.5, .5])

    def sample(self, rng, B):
        return self.pr.sample(rng, B)

    def y(self, x, F):
        out = np.zeros(len(x))
        if F.any():
            m1, m2 = self.c.dp.counts(x[F], self.c.ks + 1)
            keep = (m1 == 0) & (m2 == 0)
            if keep.any():
                idx = np.nonzero(F)[0][keep]
                out[idx] = self.pr.weight(x[idx])
        return out


class Level2:
    """pi conditioned on E_g = {>= k*+2 faults on g}, g a uniform simple path of length d+4 (windowpaths.py).
    Integrand F 1{m1 = 0, m2 = 0}; weight Z2 / m3, bounded by Z2."""
    name = "level2"
    def __init__(self, ctx):
        self.c = ctx; self.wf = ctx.wf2(); Lp = self.wf.L; self.T = ctx.ks + 2
        ks = np.arange(self.T, Lp + 1); w = binom.pmf(ks, Lp, ctx.p)
        self.kk, self.cdf = ks, np.cumsum(w / w.sum())
        self.Z = self.wf.N * binom.sf(self.T - 1, Lp, ctx.p)

    def sample(self, rng, B):
        c = self.c; x = (rng.random((B, c.n)) < c.p).astype(np.uint8)
        P = self.wf.sample(rng, B); rows = np.repeat(np.arange(B), P.shape[1])
        x[rows, P.ravel()] = 0
        K = self.kk[np.minimum(np.searchsorted(self.cdf, rng.random(B)), len(self.kk) - 1)]
        sel = rng.random(P.shape).argsort(1) < K[:, None]
        x[rows[sel.ravel()], P[sel]] = 1
        return x

    def y(self, x, F):
        out = np.zeros(len(x))
        if F.any():
            idx = np.nonzero(F)[0]
            m1, m2 = self.c.dp.counts(x[idx], self.c.ks + 1)
            idx = idx[(m1 == 0) & (m2 == 0)]
            if len(idx):
                m3 = self.wf.count(x[idx], self.T)
                out[idx] = np.where(m3 > 0, self.Z / np.maximum(m3, 1), 0.0)
        return out


class Residual2(Residual):
    """Method B restricted to failures outside U2 = {m1 > 0 or m2 > 0 or m3 > 0}."""
    name = "residual2"
    def y(self, x, F):
        out = np.zeros(len(x))
        if F.any():
            idx = np.nonzero(F)[0]
            m1, m2 = self.c.dp.counts(x[idx], self.c.ks + 1)
            idx = idx[(m1 == 0) & (m2 == 0)]
            if len(idx):
                m3 = self.c.wf2().count(x[idx], self.c.ks + 2)
                idx = idx[m3 == 0]
                out[idx] = self.pr.weight(x[idx])
        return out


class LevelPath:
    """Level b >= 2: pi conditioned on E_g = {>= k*+b faults on g}, g a uniform simple path of length d+2b.
    Integrand F 1{x contains no event of a lower level}; weight Z_b / m_b, bounded by Z_b.
    LevelPath(ctx, 2) is the same estimator as Level2."""
    def __init__(self, ctx, b):
        self.c = ctx; self.b = b; self.name = f"level{b}"
        self.wf = ctx.wf(b); Lp = self.wf.L; self.T = ctx.ks + b
        ks = np.arange(self.T, Lp + 1); w = binom.pmf(ks, Lp, ctx.p)
        self.kk, self.cdf = ks, np.cumsum(w / w.sum())
        self.Z = float(self.wf.N_exact) * binom.sf(self.T - 1, Lp, ctx.p)

    sample = Level2.sample

    def y(self, x, F):
        out = np.zeros(len(x))
        idx = uncovered(self.c, x, F, self.b - 1)
        if len(idx):
            m = self.wf.count(x[idx], self.T)
            out[idx] = np.where(m > 0, self.Z / np.maximum(m, 1), 0.0)
        return out


class ResidualPath(Residual):
    """Method B restricted to failures outside U_J (no event of levels 0..J)."""
    def __init__(self, ctx, J):
        super().__init__(ctx); self.J = J; self.name = f"residual{J}"

    def y(self, x, F):
        out = np.zeros(len(x))
        idx = uncovered(self.c, x, F, self.J)
        if len(idx):
            out[idx] = self.pr.weight(x[idx])
        return out


def uncovered(ctx, x, F, J):
    """Indices of failing rows of x that contain no event of levels 0..J (k*-chain, or >= k*+j faults on a
    simple path of length d+2j for some 1 <= j <= J)."""
    idx = np.nonzero(F)[0]
    if len(idx) == 0:
        return idx
    m1, m2 = ctx.dp.counts(x[idx], ctx.ks + 1)
    keep = (m1 == 0) if J == 0 else (m1 == 0) & (m2 == 0)
    idx = idx[keep]
    for j in range(2, J + 1):
        if len(idx) == 0:
            break
        idx = idx[ctx.wf(j).count(x[idx], ctx.ks + j) == 0]
    return idx


class Context:
    def wf2(self):
        return self.wf(2)

    def wf(self, b):
        if b not in self._wf:
            from windowpaths import WindowFamily
            self._wf[b] = WindowFamily(self.d, b)
        return self._wf[b]

    def __init__(self, d, p, dp=None, ch=None, wf2=None):
        self._wf = {} if wf2 is None else ({2: wf2} if not isinstance(wf2, dict) else wf2)
        self.d, self.p, self.n, self.ks = d, p, d * d, (d + 1) // 2
        self.HZ, _, self.L = check_code(d); self.mt = make_decoder(self.HZ, self.L)
        self.dp = dp or PathDP(d); self.ch = ch or ChainDP(self.dp)
        self.logPmin = np.log(self.ch.A) + self.ks * np.log(p) + (self.n - self.ks) * np.log1p(-p)
        self.Pmin = np.exp(self.logPmin)

    def levels(self, level0="S"):
        return [Level0S(self) if level0 == "S" else Level0P(self), Level1(self), Residual(self)]


def run_level(ctx, lev, rng, M, chunk=5000):
    """M samples of one level -> (values y, seconds)."""
    ys = []; t0 = time.perf_counter(); left = M
    while left > 0:
        b = min(chunk, left); left -= b
        x = lev.sample(rng, b); F = fails(x, ctx.HZ, ctx.L, ctx.mt)
        ys.append(lev.y(x, F))
    return np.concatenate(ys), time.perf_counter() - t0


def allocate(V, c, budget_s, floor):
    """Samples per level for a time budget, M_j proportional to sqrt(V_j / c_j), at least floor[j]."""
    V = np.maximum(np.asarray(V, float), 0.0); c = np.asarray(c, float)
    s = np.sum(np.sqrt(V * c))
    M = budget_s * np.sqrt(V / c) / s if s > 0 else np.zeros(len(V))
    return np.maximum(M, floor).astype(int)


def estimate(ctx, rng, levels, M):
    """Fixed sample counts per level -> dict with total estimate, SE and per-level detail."""
    out = dict(Pmin=ctx.Pmin, levels=[]); tot = ctx.Pmin; var = 0.0; secs = 0.0
    for lev, m in zip(levels, M):
        y, t = run_level(ctx, lev, rng, int(m))
        e = y.mean(); v = y.var(ddof=1); tot += e; var += v / len(y); secs += t
        out["levels"].append(dict(name=lev.name, M=int(m), est=float(e), var=float(v), sec=t, us=1e6 * t / len(y),
                                  hits=int((y > 0).sum()), maxshare=float(y.max() / y.sum()) if y.sum() > 0 else 0.0,
                                  Z=float(getattr(lev, "Z", np.nan))))
    out.update(est=float(tot), se=float(np.sqrt(var)), sec=secs)
    return out

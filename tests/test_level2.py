"""Exactness of level 2 and residual 2 at d=5 by full enumeration (2^25 configurations):
q sums to 1, support contains the integrand, E_q[y] = Pr(F, U2 minus U1) and Pr(F, outside U2), and the level-2
sampler matches q.  Also checks Theorem 3 at j = 2: no failure with <= k*+2 faults lies outside U2."""
import numpy as np
from scipy.stats import binom
from surface import fails
from multilevel import Context, Level2, Residual2

d, p = 5, 0.02
ctx = Context(d, p); n, ks = ctx.n, ctx.ks; wf = ctx.wf2()
X = ((np.arange(2**n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
F = np.concatenate([fails(X[i:i + 2**20], ctx.HZ, ctx.L, ctx.mt) for i in range(0, 2**n, 2**20)])
k = X.sum(1); pi = p**k * (1 - p)**(n - k); PL = (pi * F).sum()
CH = 2**15
m1, m2 = map(np.concatenate, zip(*[ctx.dp.counts(X[i:i + CH], ks + 1) for i in range(0, 2**n, CH)]))
m3 = np.concatenate([wf.count(X[i:i + CH], ks + 2) for i in range(0, 2**n, CH)])
T2 = (pi * F * (m1 == 0) * (m2 == 0) * (m3 > 0)).sum(); R2 = (pi * F * (m1 == 0) * (m2 == 0) * (m3 == 0)).sum()
assert not (F & (m1 == 0) & (m2 == 0) & (m3 == 0) & (k <= ks + 2)).any()
rng = np.random.default_rng(2)
l2 = Level2(ctx)
q = pi * m3 / l2.Z
assert abs(q.sum() - 1) < 1e-9, q.sum()
Y = np.concatenate([l2.y(X[i:i + CH], F[i:i + CH]) for i in range(0, 2**n, CH)])
assert not ((Y > 0) & (q == 0)).any() and np.isclose((q * Y).sum(), T2, rtol=1e-12)
xs = l2.sample(rng, 400_000); codes = (xs.astype(np.int64) << np.arange(n)).sum(1)
emp = np.bincount(codes, minlength=2**n) / len(codes); big = q > 2e-4
z = (emp[big] - q[big]) / np.sqrt(q[big] * (1 - q[big]) / len(codes))
assert np.mean(z**2) < 1.3 and (q[codes] > 0).all()
print(f"d=5 level2: sum q = {q.sum():.12f}, E_q[y] = target ({T2 / PL:.4%} of P_L); sampler chi2/dof = {np.mean(z**2):.3f}")
r2 = Residual2(ctx)
w = np.concatenate([r2.pr.weight(X[i:i + CH]) for i in range(0, 2**n, CH)]); qb = pi / w
Y = np.concatenate([r2.y(X[i:i + CH], F[i:i + CH]) for i in range(0, 2**n, CH)])
assert np.isclose((qb * Y).sum(), R2, rtol=1e-12)
print(f"d=5 residual2: E_q[y] = target ({R2 / PL:.5%} of P_L); Theorem 3 (j=2) holds on all 2^25 configurations")

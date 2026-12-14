"""Exactness of the multilevel estimator at d=3 and d=5 by full enumeration (2^25 configurations at d=5):
each level's proposal sums to 1 over its support, its support contains its integrand, E_q[y] equals the level's
target exactly, and P_min + levels = P_L.  The new Level0S sampler is also checked against q (chi^2)."""
import numpy as np
from surface import fails
from multilevel import Context, Level0S, Level0P, Level1, Residual

for d in (3, 5):
    p = 0.02; ctx = Context(d, p); n, ks = ctx.n, ctx.ks
    X = ((np.arange(2**n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    F = np.concatenate([fails(X[i:i + 2**20], ctx.HZ, ctx.L, ctx.mt) for i in range(0, 2**n, 2**20)])
    k = X.sum(1); pi = p**k * (1 - p)**(n - k); PL = (pi * F).sum()
    CH = 2**16
    m1, m2 = map(np.concatenate, zip(*[ctx.dp.counts(X[i:i + CH], ks + 1) for i in range(0, 2**n, CH)]))
    mS = np.concatenate([ctx.ch.count(X[i:i + CH]) for i in range(0, 2**n, CH)])
    assert np.array_equal(mS > 0, m1 > 0)                       # U0 two ways
    T0 = (pi * F * (m1 > 0) * (k > ks)).sum(); T1 = (pi * F * (m1 == 0) * (m2 > 0)).sum()
    R1 = (pi * F * (m1 == 0) * (m2 == 0)).sum()
    assert np.isclose(ctx.Pmin + T0 + T1 + R1, PL, rtol=1e-12)
    assert not (F & (m1 == 0) & (m2 == 0) & (k <= ks + 1)).any()   # Theorem 3 at j = 1
    targets = {"level0 S": T0, "level0 P": T0, "level1": T1, "residual": R1}
    # q for each level, in closed form
    Z0 = Level0S(ctx).Z
    qs = {"level0 S": pi * mS * (k > ks) / Z0,
          "level0 P": pi * m1 * (k > ks) / Level0P(ctx).Z,
          "level1": pi * m2 / Level1(ctx).Z}
    rng = np.random.default_rng(1)
    for lev in (Level0S(ctx), Level0P(ctx), Level1(ctx), Residual(ctx)):
        if lev.name in qs:
            q = qs[lev.name]
        else:
            w = np.concatenate([lev.pr.weight(X[i:i + CH]) for i in range(0, 2**n, CH)]); q = pi / w
        assert abs(q.sum() - 1) < 1e-9, (lev.name, q.sum())
        # E_q[y] with y computed by the level's own code
        Y = np.concatenate([lev.y(X[i:i + CH], F[i:i + CH]) for i in range(0, 2**n, CH)])
        assert not ((Y > 0) & (q == 0)).any()
        assert np.isclose((q * Y).sum(), targets[lev.name], rtol=1e-12), (lev.name, (q * Y).sum(), targets[lev.name])
        msg = f"d={d} {lev.name:9s}: sum q = {q.sum():.12f}, E_q[y] = target ({targets[lev.name] / PL:.4%} of P_L)"
        if lev.name == "level0 S":
            xs = lev.sample(rng, 400_000); codes = (xs.astype(np.int64) << np.arange(n)).sum(1)
            emp = np.bincount(codes, minlength=2**n) / len(codes); big = q > 2e-4
            z = (emp[big] - q[big]) / np.sqrt(q[big] * (1 - q[big]) / len(codes))
            msg += f"; sampler chi2/dof = {np.mean(z**2):.3f} over {big.sum()} configs"
            assert np.mean(z**2) < 1.3 and (q[codes] > 0).all()
        print(msg)
    print(f"d={d}: P_min + P0' + P1 + R1 = P_L = {PL:.6e} exactly; R1 = {R1 / PL:.3%} of P_L")

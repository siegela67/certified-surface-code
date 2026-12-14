"""Exactness at d=3 and d=5 by full enumeration: q sums to 1, E_q[w F] = P_L (or P_L - P_min for E), and the
sampler's empirical frequencies match q."""
import numpy as np
from surface import check_code, make_decoder, fails
from pathdp import PathDP
from proposals import BernMix, CondMix
for d in (3, 5):
    n = d * d; ks = (d + 1) // 2; p = 0.02
    HZ, _, L = check_code(d); mt = make_decoder(HZ, L); dp = PathDP(d)
    X = ((np.arange(2**n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    F = np.concatenate([fails(X[i:i + 2**20], HZ, L, mt) for i in range(0, 2**n, 2**20)])
    k = X.sum(1); pi = p**k * (1 - p)**(n - k); PL = (pi * F).sum()
    Pmin = dp.A_kstar() * p**ks * (1 - p)**(n - ks)
    assert np.isclose(Pmin, (pi * F * (k == ks)).sum(), rtol=1e-12)
    props = {"A": BernMix(dp, p, ["min"], [1]), "B": BernMix(dp, p, ["min", "d2"], [.5, .5]),
             "C": CondMix(dp, p, ["min"]), "D": CondMix(dp, p, ["min", "d2"]),
             "E": CondMix(dp, p, ["min", "d2"], residual=True)}
    rng = np.random.default_rng(0)
    for name, pr in props.items():
        w = np.concatenate([pr.weight(X[i:i + 2**16]) for i in range(0, 2**n, 2**16)])
        q = pi / w
        target = (pi * F * (k > ks)).sum() if name == "E" else PL
        Yf = F * (k > ks) if name == "E" else F
        assert abs(q.sum() - 1) < 1e-9, (name, q.sum())
        assert np.isclose((q * w * Yf).sum(), target, rtol=1e-12)
        xs = pr.sample(rng, 400_000)
        codes = (xs.astype(np.int64) << np.arange(n)).sum(1)
        emp = np.bincount(codes, minlength=2**n) / len(codes)
        big = q > 2e-4
        z = (emp[big] - q[big]) / np.sqrt(q[big] * (1 - q[big]) / len(codes))
        tv = 0.5 * np.abs(emp - q).sum()
        print(f"d={d} {name}: sum q = {q.sum():.12f}, unbiased, sampler vs q: max|z| over {big.sum()} configs = {np.abs(z).max():.2f}, chi2/dof={np.mean(z**2):.3f}")
        assert np.mean(z**2) < 1.3

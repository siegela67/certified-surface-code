"""Coverage of the interval methods on synthetic bounded data shaped like the multilevel weights:
mostly zeros (non-failing samples) and otherwise values Z/m spread over (0, 1]."""
import numpy as np, time
from ci import BettingCS, betting_interval, eb_maurer_pontil, gaussian

rng = np.random.default_rng(7)

def draw(kind, n):
    if kind == "level0-like":     # mean ~0.8, few zeros
        return np.where(rng.random(n) < 0.1, 0.0, 1.0 / rng.integers(1, 3, n))
    if kind == "level1-like":     # mean ~0.03, ~10% nonzero, heavy spread
        return np.where(rng.random(n) < 0.1, 1.0 / rng.integers(1, 20, n), 0.0)
    if kind == "rare":            # mean ~0.002
        return np.where(rng.random(n) < 0.01, 1.0 / rng.integers(1, 10, n), 0.0)

def true_mean(kind):
    return {"level0-like": 0.9 * 0.75, "level1-like": 0.1 * np.mean(1 / np.arange(1, 20)),
            "rare": 0.01 * np.mean(1 / np.arange(1, 10))}[kind]

alpha = 0.05; REPS = 1000
for kind in ("level0-like", "level1-like", "rare"):
    mu = true_mean(kind)
    for n in (10, 30, 100, 300):
        cov = {"betting CS": 0, "betting fixed-n": 0, "EB (Maurer-Pontil)": 0, "Gaussian": 0}; wid = {k: [] for k in cov}
        t0 = time.perf_counter()
        for _ in range(REPS):
            x = draw(kind, n)
            for name, f in (("betting CS", lambda x: BettingCS(alpha).update(x).interval()),
                            ("betting fixed-n", lambda x: betting_interval(x, alpha)),
                            ("EB (Maurer-Pontil)", lambda x: eb_maurer_pontil(x, alpha)),
                            ("Gaussian", lambda x: gaussian(x, alpha))):
                lo, hi = f(x); cov[name] += lo <= mu <= hi; wid[name].append((hi - lo) / mu)
        print(f"{kind:12s} n={n:5d}: " + "  ".join(f"{k} cover {cov[k] / REPS:.3f} width/mu {np.median(wid[k]):.3g}" for k in cov)
              + f"  ({time.perf_counter() - t0:.1f}s)", flush=True)
        for k in ("betting CS", "betting fixed-n"):
            assert cov[k] / REPS >= 1 - alpha - 3 * np.sqrt(alpha * (1 - alpha) / REPS), k
print("ok")

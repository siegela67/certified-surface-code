"""ChainDP against brute force: A (vs PathDP.A_kstar and vs path enumeration), m_S(x) on random configurations,
and uniformity of the chain sampler."""
import itertools
import numpy as np
from pathdp import PathDP
from paths import min_weight_paths
from chains import ChainDP

rng = np.random.default_rng(5)
for d in (3, 5, 7, 9, 11, 13):
    dp = PathDP(d); ch = ChainDP(dp); ks = (d + 1) // 2
    assert round(ch.A) == dp.A_kstar(), d
    if d > 9:
        print(f"d={d}: A = {ch.A:.0f} matches PathDP.A_kstar"); continue
    subsets = {s for P in min_weight_paths(d) for s in itertools.combinations(P, ks)}
    assert len(subsets) == round(ch.A)
    # m_S on random configurations with many faults on/near shortest paths
    x = (rng.random((400, d * d)) < rng.uniform(0.1, 0.6, (400, 1))).astype(np.uint8)
    mS = ch.count(x)
    brute = [sum(all(r[q] for q in s) for s in subsets) for r in x]
    assert np.array_equal(mS, brute), d
    # sampler: uniform over the A subsets
    if d <= 7:
        Ns = 200_000; S = np.sort(ch.sample(rng, Ns), 1)
        idx = {s: i for i, s in enumerate(sorted(subsets))}
        cnt = np.bincount([idx[tuple(r)] for r in S], minlength=len(subsets))
        e = Ns / len(subsets); chi2 = ((cnt - e) ** 2 / e).sum() / (len(subsets) - 1)
        assert 0.85 < chi2 < 1.15, chi2
        print(f"d={d}: A = {len(subsets)} by enumeration = ChainDP; m_S exact on 400 configs; sampler chi2/dof = {chi2:.3f}")
    else:
        print(f"d={d}: A = {len(subsets)} by enumeration = ChainDP; m_S exact on 400 configs")

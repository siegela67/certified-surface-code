"""Validate the DP against explicit enumeration of simple paths (as the review asks)."""
import itertools
import numpy as np
from paths import matching_graph, min_weight_paths
from pathdp import PathDP

def simple_paths(d, L):
    V, edges, LB, RB = matching_graph(d)
    adj = [[] for _ in range(V)]
    for u, v, q in edges:
        adj[u].append((v, q)); adj[v].append((u, q))
    out = []
    def rec(u, seen, qs):
        if len(qs) == L:
            if u == RB: out.append(tuple(qs))
            return
        if u == RB: return
        for v, q in adj[u]:
            if v not in seen:
                seen.add(v); rec(v, seen, qs + [q]); seen.remove(v)
    rec(LB, {LB}, [])
    return out

rng = np.random.default_rng(5)
for d in (3, 5, 7, 9):
    dp = PathDP(d); n = d * d; ks = (d + 1) // 2
    P1 = simple_paths(d, d); P2 = simple_paths(d, d + 2)
    assert len(P1) == dp.J1 == len(min_weight_paths(d)), (len(P1), dp.J1)
    assert len(P2) == dp.J2, (len(P2), dp.J2)
    assert all(len(set(p)) == d + 2 for p in P2)
    # random configurations (biased toward paths so counts are non-trivial)
    x = (rng.random((300, n)) < 0.25).astype(np.uint8)
    r, s = 7.3, 0.61
    S1, S2 = dp.scalar_sums(x, r, s)
    m1, m2 = dp.counts(x, ks + 1)
    for i in range(len(x)):
        on1 = [x[i, list(p)].sum() for p in P1]; on2 = [x[i, list(p)].sum() for p in P2]
        e1 = sum(r**k * s**(d - k) for k in on1); e2 = sum(r**k * s**(d + 2 - k) for k in on2)
        assert np.isclose(S1[i], e1, rtol=1e-10) and np.isclose(S2[i], e2, rtol=1e-10)
        assert m1[i] == sum(k >= ks for k in on1) and m2[i] == sum(k >= ks + 1 for k in on2)
    A = dp.A_kstar()
    # samplers: every sampled path is in the family, and frequencies look uniform
    sm = dp.sample_min(rng, 20000); s2 = dp.sample_d2(rng, 50000)
    set1, set2 = {tuple(sorted(p)) for p in P1}, {tuple(sorted(p)) for p in P2}
    assert all(tuple(sorted(p)) in set1 for p in sm) and all(tuple(sorted(p)) in set2 for p in s2)
    from collections import Counter
    c2 = Counter(tuple(sorted(p)) for p in s2)
    exp = len(s2) / dp.J2
    chi = sum((c2.get(p, 0) - exp)**2 / exp for p in set2)
    print(f"d={d}: J_d={dp.J1} J_d+2={dp.J2} (match enumeration); sums & counts match on 300 configs; "
          f"A_k*={A}; d+2 sampler chi2/dof={chi/max(dp.J2-1,1):.3f}")
for d in (11, 13, 15, 17, 19, 21):
    dp = PathDP(d)
    print(f"d={d}: J_d={dp.J1:,} J_d+2={dp.J2:,} A_k*={dp.A_kstar():,}")

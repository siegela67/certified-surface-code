"""WindowFamily against brute force: N (DFS enumeration of simple paths), count(x, T), sampler uniformity;
and b = 1 against the gadget DP of pathdp.py (J2 and m2) at larger d."""
import numpy as np
from paths import matching_graph
from pathdp import PathDP
from windowpaths import WindowFamily

def simple_paths(d, L):
    V, edges, LB, RB = matching_graph(d)
    adj = [[] for _ in range(V)]
    for u, v, q in edges:
        adj[u].append((v, q)); adj[v].append((u, q))
    out = []; seen = [False] * V
    def rec(v, acc):
        if len(acc) > L:
            return
        if v == RB:
            if len(acc) == L:
                out.append(tuple(acc))
            return
        seen[v] = True
        for u, q in adj[v]:
            if not seen[u] and u != LB:
                rec(u, acc + [q])
        seen[v] = False
    rec(LB, [])
    return out

rng = np.random.default_rng(3)
for d, b in ((5, 1), (5, 2), (7, 1), (7, 2), (7, 3), (9, 2)):
    wf = WindowFamily(d, b); L = d + 2 * b; T = (L + 1) // 2
    P = simple_paths(d, L)
    assert wf.N_exact == len(P) == round(wf.N), (d, b, wf.N_exact, len(P))
    x = (rng.random((300, d * d)) < rng.uniform(0.05, 0.6, (300, 1))).astype(np.uint8)
    Pa = np.array(P)
    brute = (x[:, Pa].sum(2) >= T).sum(1)
    assert np.array_equal(wf.count(x, T), brute), (d, b)
    msg = f"d={d} b={b}: N = {len(P)} = DFS; count(x, T={T}) exact on 300 configs"
    if len(P) <= 5000:
        Ns = 400 * len(P); S = wf.sample(rng, Ns)
        idx = {tuple(sorted(p)): i for i, p in enumerate(P)}
        assert len(idx) == len(P)
        cnt = np.bincount([idx[tuple(sorted(r))] for r in S], minlength=len(P))
        chi2 = ((cnt - 400) ** 2 / 400).sum() / (len(P) - 1)
        assert abs(chi2 - 1) < 4 * np.sqrt(2 / (len(P) - 1)), chi2
        msg += f"; sampler chi2/dof = {chi2:.3f}"
    print(msg, flush=True)
for d in (11, 15, 21):
    dp = PathDP(d); wf = WindowFamily(d, 1); ks = (d + 1) // 2
    assert wf.N_exact == dp.J2
    x = (rng.random((200, d * d)) < rng.uniform(0.05, 0.5, (200, 1))).astype(np.uint8)
    assert np.array_equal(wf.count(x, ks + 1), dp.counts(x, ks + 1)[1])
    print(f"d={d} b=1: N = J2 = {dp.J2:,} and count == gadget-DP m2 on 200 configs")

"""Phenomenological model checks.
(1) Lemma 4' : on the spacetime graph, window walks of length d+a with window 2a+1 are exactly the simple paths
    (counts agree with DFS; uniform sampler chi^2; threshold counts agree with brute force).
(2) Lemma 1, weighted: for every decoder failure, every LB-RB path g inside x xor c has W(x ∩ g) >= W(g)/2
    (q = p, q = 2p, q = p/2)."""
import numpy as np
from collections import deque, Counter
from pheno import Pheno, simple_paths_upto
from windowpaths import WindowFamily

rng = np.random.default_rng(11)
for d, amax in ((3, 4), (5, 2)):
    ph = Pheno(d, p=0.05)
    P = simple_paths_upto(*ph.graph(), d + amax)
    for a in range(0, amax + 1):
        wf = WindowFamily(d, a, graph=ph.graph(), L=d + a, r=2 * a + 1, n=ph.N)
        dfs = len(P.get(d + a, ()))
        assert wf.N_exact == dfs, (d, a, wf.N_exact, dfs)
        # threshold counts against brute force
        x = (rng.random((60, ph.N)) < 0.3).astype(np.uint8)
        T = (d + a + 1) // 2
        G = np.zeros((len(P[d + a]), ph.N), np.uint8)
        for i, g in enumerate(P[d + a]):
            G[i, list(g)] = 1
        brute = ((x.astype(int) @ G.T) >= T).sum(1)
        assert np.array_equal(wf.count(x, T).round().astype(int), brute), (d, a)
        # sampler: uniform over paths
        if dfs <= 400:
            S = wf.sample(rng, 300 * dfs); idx = {g: i for i, g in enumerate(sorted(P[d + a]))}
            c = np.bincount([idx[tuple(sorted(r))] for r in S.tolist()], minlength=dfs)
            chi = ((c - 300) ** 2 / 300).sum() / (dfs - 1)
            assert abs(chi - 1) < 4 * np.sqrt(2 / (dfs - 1)), chi
        else:
            chi = float("nan")
        print(f"d={d} a={a}: {dfs} simple paths of length d+{a} (DFS) = window walks; threshold counts exact; "
              f"sampler chi2/dof {chi:.3f}; {wf.S} states", flush=True)

for d in (3, 5, 7):
    for qr in (1.0, 2.0, 0.5):
        ph = Pheno(d, p=0.04, q=0.04 * qr)
        x = ph.sample(rng, 30000); c = ph.correction(x); y = x ^ c
        F = ((y.astype(int) @ ph.Lv) % 2).astype(bool)
        assert np.array_equal(F, ph.fails(x))
        bad = 0; extra = Counter()
        for i in np.nonzero(F)[0]:
            adj = {}
            for u, v, f in ph.edges:
                if y[i, f]:
                    adj.setdefault(u, []).append((v, f)); adj.setdefault(v, []).append((u, f))
            prev = {ph.LB: None}; Q = deque([ph.LB])
            while Q:
                u = Q.popleft()
                for v, f in adj.get(u, []):
                    if v not in prev:
                        prev[v] = (u, f); Q.append(v)
            assert ph.RB in prev
            fs = []; v = ph.RB
            while prev[v]:
                v, f = prev[v]; fs.append(f)
            fs = np.array(fs); Wg = ph.w[fs].sum(); Wx = (ph.w[fs] * x[i, fs]).sum()
            bad += Wx < Wg / 2 - 1e-9; extra[len(fs) - d] += 1
        print(f"d={d} q/p={qr}: {F.sum()} failures; weighted Lemma 1 violations {bad}; witness length - d: {dict(sorted(extra.items()))}", flush=True)
        assert bad == 0
print("ok")

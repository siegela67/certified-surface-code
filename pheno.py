"""Experiment 6, Track 2, Stage A/B: phenomenological noise on the rotated surface code (memory, X errors).

T noisy rounds, then a perfect round from the data readout.  Fault variables (independent):
  data   (q, t), t = 1..T : X error on qubit q before round t, probability p        index q + n (t-1)
  meas   (s, t), t = 1..T : flipped outcome of Z-check s in round t, probability q   index n T + s + nc (t-1)
Detectors D(s, t) = m(s, t) xor m(s, t-1), t = 1..T+1 (m(s, 0) = 0, m(s, T+1) perfect).
  data (q, t) flips D(s, t) for the checks s of q        -> space edge in time slice t (or to LB / RB)
  meas (s, t) flips D(s, t) and D(s, t+1)                -> time edge
The decoder is MWPM (PyMatching) on this graph with weights log((1-p)/p) and log((1-q)/q), the maximum-likelihood
weights; for q = p every edge has the same weight.

Geometry: the 2D layer (distance from the left boundary) of a detector does not change along time edges, so a
LB-RB path needs >= d space edges; the shortest ones (length d) lie in a single slice.  Path lengths are d, d+1,
d+2, ... (no parity constraint any more).
"""
import itertools
import numpy as np, pymatching
from surface import check_code
from paths import matching_graph


class Pheno:
    def __init__(self, d, T=None, p=0.001, q=None):
        self.d = d; self.T = T = T or d; self.p = p; self.q = p if q is None else q
        HZ, _, L = check_code(d); self.HZ, self.L2 = HZ, L
        n, nc = d * d, HZ.shape[0]; self.n2, self.nc = n, nc
        V2, e2, LB2, RB2 = matching_graph(d)          # 2D edges (u, v, qubit), with LB2 = nc, RB2 = nc + 1
        self.e2 = e2
        nodes = nc * (T + 1); self.LB, self.RB = nodes, nodes + 1; self.V = nodes + 2
        node = lambda s, t: s + nc * (t - 1)
        self.N = n * T + nc * T
        edges = []                                     # (u, v, fault index)
        for t in range(1, T + 1):
            for u, v, qq in e2:
                a = node(u, t)
                b = self.LB if v == LB2 else self.RB if v == RB2 else node(v, t)
                edges.append((a, b, qq + n * (t - 1)))
        for t in range(1, T + 1):
            for s in range(nc):
                edges.append((node(s, t), node(s, t + 1), n * T + s + nc * (t - 1)))
        self.edges = sorted(edges, key=lambda e: e[2])
        assert [e[2] for e in self.edges] == list(range(self.N))
        H = np.zeros((nodes, self.N), np.uint8)
        for u, v, f in self.edges:
            for a in (u, v):
                if a < nodes:
                    H[a, f] ^= 1
        self.H = H
        self.Lv = np.zeros(self.N, np.uint8)
        for t in range(1, T + 1):
            self.Lv[n * (t - 1):n * t] = L
        self.is_data = np.arange(self.N) < n * T
        self.prob = np.where(self.is_data, self.p, self.q)
        self.w = np.log((1 - self.prob) / self.prob)
        self.m_obs = pymatching.Matching.from_check_matrix(H, weights=self.w, faults_matrix=self.Lv.reshape(1, -1))
        self.m_cor = pymatching.Matching.from_check_matrix(H, weights=self.w)
        self.ks = (d + 1) // 2

    # ---- noise and decoding
    def sample(self, rng, B):
        return (rng.random((B, self.N)) < self.prob).astype(np.uint8)

    def fails(self, x):
        syn = (x.astype(np.int32) @ self.H.T.astype(np.int32)) % 2
        pred = self.m_obs.decode_batch(syn.astype(np.uint8))[:, 0].astype(bool)
        return ((x.astype(np.int32) @ self.Lv) % 2).astype(bool) ^ pred

    def correction(self, x):
        syn = (x.astype(np.int32) @ self.H.T.astype(np.int32)) % 2
        return self.m_cor.decode_batch(syn.astype(np.uint8))

    def logprob(self, x):
        lp, lq = np.log(self.prob), np.log1p(-self.prob)
        return (x * lp + (1 - x) * lq).sum(-1)

    # ---- graph views
    def graph(self):
        """(V, edges, LB, RB) in the format WindowFamily.from_graph expects."""
        return self.V, self.edges, self.LB, self.RB

    def slice_view(self, x):
        """(B, T, n) data faults per slice, for the 2D chain DP."""
        return x[:, :self.n2 * self.T].reshape(len(x), self.T, self.n2)


def simple_paths_upto(V, edges, LB, RB, Lmax):
    """Enumerate simple LB-RB paths of length <= Lmax as sorted tuples of fault indices (small graphs only)."""
    adj = [[] for _ in range(V)]
    for u, v, f in edges:
        adj[u].append((v, f)); adj[v].append((u, f))
    out = {}; seen = [False] * V
    def rec(v, path):
        if v == RB:
            out.setdefault(len(path), set()).add(tuple(sorted(path))); return
        if len(path) >= Lmax:
            return
        seen[v] = True
        for u, f in adj[v]:
            if not seen[u] and u != LB:
                path.append(f); rec(u, path); path.pop()
        seen[v] = False
    rec(LB, [])
    return out

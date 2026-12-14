"""Path families by dynamic programming, no enumeration.

Matching graph for X errors: Z checks + left boundary LB + right boundary RB, one edge per qubit.
Every edge joins adjacent BFS layers from LB (checked), so every edge has a direction low -> high layer.
  * min family   : LB->RB paths of length d       = all-forward walks LB->RB
  * d+2 family   : simple LB->RB paths of length d+2 = forward walks with exactly one backward step.
    Writing the back step as edge e = (w -> b) traversed b -> w, a simple d+2 path is
        LB ~> a -> b -> w -> b' ~> RB      with a != w, b' != b, w != LB, b != RB,
    and the sum over all of them of prod_edges c is
        sum_e c_e (F(b) - c_e F(w)) (G(w) - c_e G(b))
    with F(v) = sum over forward walks LB~>v (not through RB), G(v) = sum over forward walks v~>RB.
Two evaluation modes, vectorised over a batch of configurations x:
  * scalar: c_e = r if x_e else s              -> sum over paths of prod c   (Bernoulli mixtures A, B)
  * count : c_e = z^{x_e} truncated at z^T     -> number of paths with >= T faults (conditional C, D, E)
"""
from collections import deque
import numpy as np
from math import comb
from paths import matching_graph


class PathDP:
    def __init__(self, d):
        self.d = d
        V, edges, LB, RB = matching_graph(d)
        self.V, self.LB, self.RB = V, LB, RB
        adj = [[] for _ in range(V)]
        for u, v, q in edges:
            adj[u].append(v); adj[v].append(u)
        lay = [-1] * V; lay[LB] = 0; Q = deque([LB])
        while Q:
            u = Q.popleft()
            for v in adj[u]:
                if lay[v] < 0:
                    lay[v] = lay[u] + 1; Q.append(v)
        self.lay = np.array(lay)
        fe = []
        for u, v, q in edges:
            assert abs(lay[u] - lay[v]) == 1
            fe.append((u, v, q) if lay[u] < lay[v] else (v, u, q))
        self.fwd = sorted(fe, key=lambda e: self.lay[e[1]])                 # in increasing head layer
        self.bwd = sorted(fe, key=lambda e: -self.lay[e[0]])                # in decreasing tail layer
        self.gad = [(w, b, q) for (w, b, q) in fe if w != LB and b != RB]   # candidate back-step edges
        self.preds = [[(u, q) for (u, v, q) in fe if v == x] for x in range(V)]
        self.succs = [[(v, q) for (u, v, q) in fe if u == x] for x in range(V)]
        # path counts
        # exact integer path counts (Python ints: J2 exceeds 2^53 for d >= 43); float copies for sampling weights
        one = np.ones((1, d * d), np.uint8)
        NF, NG = self._scalar_FG(one, 1, 1, dtype=object)
        self.J1 = int(NF[RB, 0])
        self.J2 = int(self._gadget_scalar(NF, NG, one, 1, 1)[0])
        self.NF, self.NG = NF[:, 0].astype(float), NG[:, 0].astype(float)
        self._build_samplers()

    # ---------- scalar mode
    def _scalar_FG(self, x, r, s, dtype=float):
        B = x.shape[0]
        c = np.where(x > 0, r, s)
        F = np.zeros((self.V, B), dtype=dtype); F[self.LB] = 1
        for u, v, q in self.fwd:
            if u != self.RB:
                F[v] += F[u] * c[:, q]
        G = np.zeros((self.V, B), dtype=dtype); G[self.RB] = 1
        for u, v, q in self.bwd:
            if v != self.LB:
                G[u] += c[:, q] * G[v]
        return F, G

    def _gadget_scalar(self, F, G, x, r, s):
        c = np.where(x > 0, r, s)
        Fn = F.copy(); Fn[self.RB] = 0            # F~: walks may not continue through RB
        tot = np.zeros(x.shape[0], dtype=F.dtype)
        for w, b, q in self.gad:
            ce = c[:, q]
            tot += ce * (Fn[b] - ce * Fn[w]) * (G[w] - ce * G[b])
        return tot

    def scalar_sums(self, x, r, s, dtype=float):
        """(sum over min paths, sum over d+2 paths) of prod_e c_e, c_e = r if x_e else s.
        dtype=object with fractions.Fraction r, s gives exact rational arithmetic (precision tests)."""
        F, G = self._scalar_FG(x, r, s, dtype)
        return F[self.RB], self._gadget_scalar(F, G, x, r, s)

    # ---------- count mode (truncated generating polynomials, index T means '>= T')
    @staticmethod
    def _shift(P, xe, T):
        S = np.zeros_like(P)
        S[:, 1:T] = P[:, :T - 1]
        S[:, T] = P[:, T] + P[:, T - 1]
        return np.where(xe[:, None] > 0, S, P)

    def counts(self, x, T, dtype=float):
        """For each configuration: (#min paths with >= T-1 faults, #d+2 paths with >= T faults).
        Use T = k*+1: thresholds are ceil(d/2) = k* and ceil((d+2)/2) = k*+1."""
        B = x.shape[0]
        F = np.zeros((self.V, B, T + 1), dtype=dtype); F[self.LB, :, 0] = 1
        for u, v, q in self.fwd:
            if u != self.RB:
                F[v] += self._shift(F[u], x[:, q], T)
        G = np.zeros((self.V, B, T + 1), dtype=dtype); G[self.RB, :, 0] = 1
        for u, v, q in self.bwd:
            if v != self.LB:
                G[u] += self._shift(G[v], x[:, q], T)
        m1 = F[self.RB][:, T - 1:].sum(1)
        Fn = F.copy(); Fn[self.RB] = 0
        m2 = np.zeros(B, dtype=dtype)
        for w, b, q in self.gad:
            xe = x[:, q]
            P = self._shift(Fn[b] - self._shift(Fn[w], xe, T), xe, T)
            Qp = G[w] - self._shift(G[b], xe, T)
            tail = np.cumsum(Qp[:, ::-1], axis=1)[:, ::-1]           # tail[:, j] = sum_{j' >= j} Q_j'
            # sum_{i+j >= T} P_i Q_j = sum_i P_i * tail[T - i]
            m2 += (P * tail[:, T - np.arange(T + 1)]).sum(1)
        return m1, m2

    # ---------- exact count of failing k*-configurations (chains of k* edges on a shortest path)
    def A_kstar(self):
        d, ks = self.d, (self.d + 1) // 2
        # edges on shortest LB->RB paths: NF(u) * NG(v) > 0
        sp = [(u, v, q) for (u, v, q) in self.fwd if u != self.RB and self.NF[u] > 0 and self.NG[v] > 0]
        nodes_reach = {}
        succ = [[] for _ in range(self.V)]
        for u, v, q in sp:
            succ[u].append(v)
        def reach(s):
            seen = {s}; st = [s]
            while st:
                a = st.pop()
                for b in succ[a]:
                    if b not in seen:
                        seen.add(b); st.append(b)
            return seen
        R = {v: reach(v) for v in range(self.V)}
        order = sorted(sp, key=lambda e: self.lay[e[0]])
        N = {e: [0] * (ks + 1) for e in order}
        for e in order:
            N[e][1] = 1
        for i, e in enumerate(order):
            for e2 in order[:i]:
                if self.lay[e2[1]] <= self.lay[e[0]] and e[0] in R[e2[1]]:
                    for j in range(2, ks + 1):
                        N[e][j] += N[e2][j - 1]
        return sum(N[e][ks] for e in order)

    # ---------- uniform path samplers
    def _build_samplers(self):
        V = self.V
        md = max(len(p) for p in self.preds)
        self.pu = np.full((V, md), -1); self.pq = np.full((V, md), -1); self.pw = np.zeros((V, md))
        for v in range(V):
            for i, (u, q) in enumerate(self.preds[v]):
                if u == self.RB:
                    continue
                self.pu[v, i], self.pq[v, i], self.pw[v, i] = u, q, self.NF[u]
        ms = max(len(s) for s in self.succs)
        self.su = np.full((V, ms), -1); self.sq = np.full((V, ms), -1); self.sw = np.zeros((V, ms))
        for v in range(V):
            for i, (u, q) in enumerate(self.succs[v]):
                if u == self.LB:
                    continue
                self.su[v, i], self.sq[v, i], self.sw[v, i] = u, q, self.NG[u]
        Fn = self.NF.copy(); Fn[self.RB] = 0
        self.gw = np.array([(Fn[b] - Fn[w]) * (self.NG[w] - self.NG[b]) for w, b, q in self.gad])
        assert (self.gw >= 0).all() and abs(self.gw.sum() - self.J2) <= 1e-12 * self.J2 + 0.5

    @staticmethod
    def _pick(rng, W):
        W = W / W.sum(1, keepdims=True)
        return (rng.random(W.shape[0])[:, None] > np.cumsum(W, 1)).sum(1)

    def _trace_back(self, rng, cur, out, col0):
        """Uniform forward-walk from LB to cur, written backwards into out[:, col0], out[:, col0-1], ..."""
        col = col0
        while (cur != self.LB).any():
            act = cur != self.LB
            i = self._pick(rng, self.pw[cur[act]])
            out[act, col] = self.pq[cur[act], i]
            cur = cur.copy(); cur[act] = self.pu[cur[act], i]
            col -= 1
        return out

    def sample_min(self, rng, B):
        out = np.full((B, self.d), -1)
        self._trace_back(rng, np.full(B, self.RB), out, self.d - 1)
        # all min paths have exactly d edges, so columns fill exactly
        return out

    def sample_d2(self, rng, B):
        L = self.d + 2
        out = np.full((B, L), -1)
        g = rng.choice(len(self.gad), size=B, p=self.gw / self.gw.sum())
        W, Bn, Q = (np.array([self.gad[i][j] for i in g]) for j in range(3))
        # a: predecessor of b, a != w, weight NF~(a)
        pw = self.pw[Bn] * (self.pu[Bn] != W[:, None])
        i = self._pick(rng, pw)
        A = self.pu[Bn, i]; qab = self.pq[Bn, i]
        # b': successor of w, b' != b, weight NG(b')
        sw = self.sw[W] * (self.su[W] != Bn[:, None])
        j = self._pick(rng, sw)
        Bp = self.su[W, j]; qwb = self.sq[W, j]
        # prefix LB ~> a has lay(a) edges; then ab, e, wb', suffix b' ~> RB has d - lay(b') edges
        la = self.lay[A]
        for t in np.unique(la):
            rows = np.nonzero(la == t)[0]
            sub = np.full((len(rows), L), -1)
            self._trace_back(rng, A[rows], sub, t - 1)
            out[rows, :t] = sub[:, :t]
            out[rows, t] = qab[rows]; out[rows, t + 1] = Q[rows]; out[rows, t + 2] = qwb[rows]
        cur = Bp.copy(); col = self.lay[A] + 3
        while (cur != self.RB).any():
            act = np.nonzero(cur != self.RB)[0]
            k = self._pick(rng, self.sw[cur[act]])
            out[act, col[act]] = self.sq[cur[act], k]
            cur[act] = self.su[cur[act], k]; col[act] += 1
        assert (out >= 0).all()
        return out

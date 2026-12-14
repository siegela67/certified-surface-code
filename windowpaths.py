"""Simple LB-RB paths of length d+2b, exactly, via window walks (review §9: length-(d+4) path sampling).

Lemma (THEORY.md, Lemma 4): in the layered graph a walk of length d+2b has exactly b backward steps, and a closed
sub-walk of length g needs g/2 backward steps, so a node can only be revisited within 2b steps.  Hence the
LB-RB walks of length d+2b that never revisit any of their last 2b+1 nodes are exactly the simple paths of that
length.  States = tuples of the last r = 2b+1 nodes.

  N            exact number of simple paths of length L = d + 2b
  sample()     uniform random simple path of length L (rows of qubit indices)
  count(x, T)  number of such paths with >= T faulty edges, per row of x (truncated generating polynomials;
               the shared transition matrix is applied to the whole batch, faulty edges are corrected per row)
"""
import numpy as np
import scipy.sparse as sp
from paths import matching_graph


class WindowFamily:
    def __init__(self, d, b, graph=None, L=None, r=None, n=None):
        """Default: the 2D matching graph, paths of length d + 2b, window r = 2b + 1.
        graph = (V, edges, LB, RB) with edges (u, v, fault index), plus L, r, n: any graph whose simple LB-RB
        paths of length L are exactly the LB-RB walks of length L with no revisit inside a window of r nodes
        (spacetime graph: L = d + a, r = 2a + 1; THEORY.md, Lemma 4')."""
        if graph is None:
            self.d, self.b, self.L = d, b, d + 2 * b; r = 2 * b + 1
            V, edges, LB, RB = matching_graph(d)
            self.n = d * d
        else:
            self.d, self.b, self.L = d, b, L
            V, edges, LB, RB = graph
            self.n = n
        adj = [[] for _ in range(V)]
        for u, v, q in edges:
            adj[u].append((v, q)); adj[v].append((u, q))
        states = {}
        def sid(s):
            if s not in states:
                states[s] = len(states); todo.append(s)
            return states[s]
        todo = []; starts = []
        for v, q in adj[LB]:
            if v != RB:
                starts.append((sid((LB, v)[-r:]), q))
        trans = []
        while todo:
            s = todo.pop(); a = states[s]; v = s[-1]
            for u, q in adj[v]:
                if u in (LB, RB) or u in s:
                    continue
                trans.append((a, sid((s + (u,))[-r:]), q))
        S = len(states); self.S = S
        ends = [(states[s], q) for s in states for (u, q) in adj[s[-1]] if u == RB]
        self.ta = np.array([t[0] for t in trans]); self.tb = np.array([t[1] for t in trans])
        self.tq = np.array([t[2] for t in trans])
        self.Tm = sp.csr_matrix((np.ones(len(trans)), (self.tb, self.ta)), shape=(S, S))   # new = Tm @ old
        self.st = np.array([s for s, _ in starts]); self.sq = np.array([q for _, q in starts])
        self.es = np.array([s for s, _ in ends]); self.eq = np.array([q for _, q in ends])
        # completions: h[t][s] = number of ways to finish from state s with t interior steps then an RB edge
        endw = np.bincount(self.es, minlength=S).astype(float)
        h = [endw]
        for _ in range(self.L - 2):
            h.append(self.Tm.T @ h[-1])
        self.h = h
        self.N = float(h[self.L - 2][self.st].sum())
        # exact integer count (for reporting): repeat with Python ints
        hi = [np.bincount(self.es, minlength=S).astype(object)]
        Tt = [[] for _ in range(S)]
        for a, bb, _ in trans:
            Tt[a].append(bb)
        for _ in range(self.L - 2):
            prev = hi[-1]; hi.append(np.array([sum(prev[c] for c in Tt[a]) for a in range(S)] or [0], dtype=object))
        self.N_exact = int(sum(hi[self.L - 2][s] for s in self.st))
        # padded out-lists for sampling
        deg = np.bincount(self.ta, minlength=S); md = max(int(deg.max()), 1)
        order = np.argsort(self.ta, kind="stable"); ptr = np.concatenate([[0], np.cumsum(deg)])
        self.on = np.full((S, md), -1); self.oq = np.full((S, md), -1)
        for a in range(S):
            k = order[ptr[a]:ptr[a + 1]]
            self.on[a, :len(k)] = self.tb[k]; self.oq[a, :len(k)] = self.tq[k]
        self.eo = [[] for _ in range(S)]
        for s, q in ends:
            self.eo[s].append(q)
        # qubit -> transitions, for per-row corrections
        self.by_q = [np.nonzero(self.tq == q)[0] for q in range(self.n)]

    @staticmethod
    def _pick(rng, W):
        c = np.cumsum(W, 1)
        return (rng.random(W.shape[0])[:, None] * c[:, -1:] > c).sum(1)

    def sample(self, rng, B):
        L = self.L; out = np.empty((B, L), int)
        w0 = self.h[L - 2][self.st]
        i = self._pick(rng, np.broadcast_to(w0, (B, len(w0))))
        cur = self.st[i]; out[:, 0] = self.sq[i]
        for t in range(L - 2, 0, -1):
            nxt = self.on[cur]
            W = np.where(nxt >= 0, self.h[t - 1][np.maximum(nxt, 0)], 0.0)
            j = self._pick(rng, W)
            out[:, L - 1 - t] = self.oq[cur, j]; cur = nxt[np.arange(B), j]
        out[:, L - 1] = [self.eo[c][rng.integers(len(self.eo[c]))] for c in cur]
        return out

    @staticmethod
    def _shift(P, T):
        """Multiply by z, saturating at z^T. P: (..., T+1)."""
        Sx = np.zeros_like(P); Sx[..., 1:T] = P[..., :T - 1]; Sx[..., T] = P[..., T] + P[..., T - 1]
        return Sx

    def count(self, x, T):
        B = len(x); S = self.S; K = T + 1
        P = np.zeros((S, B, K))
        f0 = x[:, self.sq].astype(bool)                        # (B, starts)
        for i, s in enumerate(self.st):
            P[s, ~f0[:, i], 0] += 1; P[s, f0[:, i], 1 if T > 1 else T] += 1
        rows, cols = np.nonzero(x)                             # faulty (row, qubit) pairs
        tr = [self.by_q[q] for q in cols]
        if len(tr):
            ln = np.array([len(t) for t in tr]); fb = np.repeat(rows, ln); ft = np.concatenate(tr)
        else:
            fb = ft = np.zeros(0, int)
        fa, fbn = self.ta[ft], self.tb[ft]
        for _ in range(self.L - 2):
            new = (self.Tm @ P.reshape(S, B * K)).reshape(S, B, K)
            if len(ft):
                old = P[fa, fb]                               # (pairs, K)
                np.add.at(new, (fbn, fb), self._shift(old, T) - old)
            P = new
        # final edge into RB
        m = np.zeros(B)
        for s, q in zip(self.es, self.eq):
            v = P[s]                                           # (B, K)
            fq = x[:, q].astype(bool)
            m += np.where(fq, v[:, T] + v[:, T - 1], v[:, T])
        return m

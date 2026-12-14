"""Distinct minimum-weight failing subsets ("k*-chains"), review §6.

By Theorem 2 / Corollary 2b the failing k*-configurations are exactly the k*-chains in the shortest-path DAG D:
k* edges of D, ordered by layer, each reachable in D from the previous one.  Here
  * Prec[e, e'] = 1  iff  e precedes e'  (head of e reaches tail of e' in D, equality allowed)
  * Suf_j[e]    = number of j-chains whose first edge is e    (Suf_1 = 1, Suf_j = Prec @ Suf_{j-1})
  * A           = sum_e Suf_k*[e]
  * m_S(x)      = number of k*-chains inside x                 (N_1 = x_D, N_j = x_D * (N_{j-1} @ Prec))
  * sample()    = a uniformly random k*-chain (first edge ~ Suf_k*, then successors ~ Prec * Suf).
All counts are sums of non-negative terms, so floating point loses no accuracy to cancellation.
"""
import numpy as np


class ChainDP:
    def __init__(self, dp):
        self.dp = dp
        d = dp.d; self.ks = (d + 1) // 2
        D = [(u, v, q) for (u, v, q) in dp.fwd if u != dp.RB and dp.NF[u] > 0 and dp.NG[v] > 0]
        D.sort(key=lambda e: dp.lay[e[0]])
        self.E = D; self.q = np.array([e[2] for e in D]); m = len(D)
        # node reachability inside D, by decreasing layer
        V = dp.V; R = np.zeros((V, V), bool); np.fill_diagonal(R, True)
        succ = [[] for _ in range(V)]
        for u, v, _ in D:
            succ[u].append(v)
        for a in sorted(range(V), key=lambda a: -dp.lay[a]):
            for b in succ[a]:
                R[a] |= R[b]
        U = np.array([e[0] for e in D]); W = np.array([e[1] for e in D])
        self.Prec = R[W][:, U].astype(float)          # Prec[e, e'] = R[head(e), tail(e')]
        np.fill_diagonal(self.Prec, 0.0)
        Suf = [None, np.ones(m)]
        for j in range(2, self.ks + 1):
            Suf.append(self.Prec @ Suf[-1])
        self.Suf = Suf
        self.A = float(Suf[self.ks].sum())

    def count_dense(self, x):
        """m_S(x) with the full |D| x |D| precedence matrix (reference implementation)."""
        X = x[:, self.q].astype(float)
        N = X
        for _ in range(self.ks - 1):
            N = X * (N @ self.Prec)
        return N.sum(1)

    def count(self, x):
        """m_S(x): number of distinct k*-chains (= failing k*-subsets) contained in each row of x.
        Works on each row's faulty D-edges only: cost O(f^2 k*) per row for f faulty edges, independent of d."""
        m = len(self.E)
        if not hasattr(self, "_Pp"):
            self._Pp = np.zeros((m + 1, m + 1)); self._Pp[:m, :m] = self.Prec
        X = x[:, self.q].astype(bool)
        f = X.sum(1); Fm = max(int(f.max()), 1)
        # indices of faulty D-edges per row, padded with the dummy index m
        order = np.argsort(~X, axis=1, kind="stable")[:, :Fm]
        idx = np.where(np.arange(Fm)[None, :] < f[:, None], order, m)
        P = self._Pp[idx[:, :, None], idx[:, None, :]]            # (B, Fm, Fm) sub-precedence
        valid = (idx < m).astype(float)
        N = valid
        for _ in range(self.ks - 1):
            N = valid * np.einsum("bi,bij->bj", N, P)
        return N.sum(1)

    def sample(self, rng, B):
        """B uniformly random k*-chains, as (B, k*) arrays of qubit indices."""
        ks = self.ks; out = np.empty((B, ks), int)
        w = np.broadcast_to(self.Suf[ks], (B, len(self.E)))
        cur = None
        for i in range(ks):
            if i > 0:
                w = self.Prec[cur] * self.Suf[ks - i][None, :]
            c = np.cumsum(w, 1)
            cur = (rng.random(B)[:, None] * c[:, -1:] > c).sum(1)
            out[:, i] = self.q[cur]
        return out

"""Rigorous upper bound on the residual R_J = Pr(F, X not in U_J), review §5.

By Lemma 1 every failure has a simple LB-RB path g with |x ∩ g| >= |g|/2.  If X is not in U_J that path has length
L >= d + 2(J+1)  (otherwise X would be in U_J), so
        R_J <= sum_{L >= d+2J+2, L ≡ d mod 2}  N_L * b_L(p),     b_L(p) = P(Bin(L, p) >= (L+1)/2),
with N_L the number of simple LB-RB paths of length L (L <= V-1).  N_L is replaced by an upper bound: the number
of LB-RB walks of length L whose interior avoids LB, RB and never revisits any of its previous r nodes
("r-window walks").  Every simple path is such a walk, so the bound stays rigorous for every r; larger r is tighter.
r = 1 is the non-backtracking count.  Counts are carried in log scale (they overflow float64 for d ~ 51).
"""
import numpy as np
import scipy.sparse as sp
from scipy.stats import binom
from scipy.special import logsumexp
from paths import matching_graph


def window_walk_logcounts(d, r, Lmax=None):
    """log N_L^(r) for L = 0..Lmax: LB-RB walks with interior avoiding {LB, RB} and no node equal to any of the
    previous r nodes.  State = tuple of the last min(r, steps) nodes."""
    V, edges, LB, RB = matching_graph(d)
    adj = [set() for _ in range(V)]
    for u, v, q in edges:
        adj[u].add(v); adj[v].add(u)
    # parallel edges (two qubits joining the same pair) only occur between a boundary check and LB/RB, and a simple
    # path uses LB / RB only as its first / last node, so the edge multiplicity there is handled by mult[].
    mult = {}
    for u, v, q in edges:
        mult[(u, v)] = mult.get((u, v), 0) + 1; mult[(v, u)] = mult.get((v, u), 0) + 1
    Lmax = Lmax or V - 1
    # enumerate reachable states: tuples (v_{t-r+1}, ..., v_t) with v_t interior; start states after the first step
    start = {}
    for v in adj[LB]:
        if v != RB:
            start[(LB, v)[-r:] if r > 1 else (v,)] = mult[(LB, v)]
    states = {}; frontier = list(start); trans = []
    def sid(s):
        if s not in states:
            states[s] = len(states); frontier.append(s)
        return states[s]
    for s in list(start):
        sid(s)
    frontier = list(states)
    while frontier:
        s = frontier.pop()
        a = states[s]; v = s[-1]
        for u in adj[v]:
            if u in (LB, RB) or u in s:
                continue
            ns = (s + (u,))[-r:]
            trans.append((a, sid(ns), mult[(v, u)]))
    S = len(states)
    T = sp.csr_matrix(([t[2] for t in trans], ([t[1] for t in trans], [t[0] for t in trans])), shape=(S, S))
    endw = np.zeros(S)                                    # multiplicity of the final edge into RB
    for s, a in states.items():
        endw[a] = mult.get((s[-1], RB), 0)
    vec = np.zeros(S)
    for s, c in start.items():
        vec[states[s]] = c
    logc = np.full(Lmax + 1, -np.inf); scale = 0.0
    if (LB, RB) in mult:
        logc[1] = np.log(mult[(LB, RB)])
    for L in range(2, Lmax + 1):                         # vec = walks of L-1 steps ending at an interior node
        tot = endw @ vec
        if tot > 0:
            logc[L] = np.log(tot) + scale
        vec = T @ vec; m = vec.max()
        if m == 0:
            break
        vec /= m; scale += np.log(m)
    return logc, S


def log_tail(L, p):
    return binom.logsf((L + 1) // 2 - 1, L, p)          # log P(Bin(L,p) >= ceil(L/2)), L odd


def residual_bound(logN, d, p, J):
    """Upper bound on R_J (and its terms) from log path-count bounds logN[L]."""
    Ls = np.arange(d + 2 * (J + 1), len(logN), 2)
    terms = np.array([logN[L] + log_tail(L, p) for L in Ls])
    terms = terms[np.isfinite(terms)]
    return float(np.exp(logsumexp(terms))) if len(terms) else 0.0, Ls, terms


def simple_path_counts(d, cap=None):
    """Exact N_L by DFS over simple LB-RB paths (small d only)."""
    V, edges, LB, RB = matching_graph(d)
    adj = [[] for _ in range(V)]
    for u, v, q in edges:
        adj[u].append(v); adj[v].append(u)
    N = np.zeros(V, dtype=np.int64); seen = [False] * V
    def rec(v, L):
        if v == RB:
            N[L] += 1; return
        seen[v] = True
        for u in adj[v]:
            if not seen[u] and (u != LB):
                rec(u, L + 1)
        seen[v] = False
    rec(LB, 0)
    return N

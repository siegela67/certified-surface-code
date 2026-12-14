"""Minimum-weight X-logical paths of the rotated surface code (left boundary -> right boundary)."""
import itertools
from collections import deque
import numpy as np
from surface import rotated_surface_code

def matching_graph(d):
    HZ, _, L = rotated_surface_code(d)
    n = d * d
    nc = HZ.shape[0]
    LB, RB = nc, nc + 1
    edges = []                               # (u, v, qubit)
    for q in range(n):
        ch = list(np.nonzero(HZ[:, q])[0])
        if len(ch) == 2:
            edges.append((ch[0], ch[1], q))
        else:
            assert len(ch) == 1
            edges.append((ch[0], LB if q % d == 0 else RB, q))
    return nc + 2, edges, LB, RB

def min_weight_paths(d):
    """All shortest LB->RB paths, as sorted tuples of qubits. They have length d."""
    V, edges, LB, RB = matching_graph(d)
    adj = [[] for _ in range(V)]
    for u, v, q in edges:
        adj[u].append((v, q)); adj[v].append((u, q))
    def bfs(s):
        dist = [-1] * V; dist[s] = 0; Q = deque([s])
        while Q:
            u = Q.popleft()
            for v, _ in adj[u]:
                if dist[v] < 0 and v not in (LB, RB) or (dist[v] < 0 and v != LB and v == RB):
                    dist[v] = dist[u] + 1; Q.append(v)
        return dist
    dL = bfs(LB)
    D = dL[RB]
    assert D == d, (D, d)
    # DFS along strictly-increasing dL
    paths = []
    def rec(u, acc):
        if u == RB:
            paths.append(tuple(sorted(acc))); return
        for v, q in adj[u]:
            if v != LB and dL[v] == dL[u] + 1:
                rec(v, acc + [q])
    rec(LB, [])
    return sorted(set(paths))

if __name__ == "__main__":
    for d in (3, 5, 7, 9, 11):
        P = min_weight_paths(d)
        print(f"d={d}: {len(P)} minimum-weight logical paths (length {len(P[0])})")

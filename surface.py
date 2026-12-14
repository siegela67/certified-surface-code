"""Rotated surface code, code-capacity X noise, MWPM decoder (PyMatching)."""
import numpy as np
import pymatching

def rotated_surface_code(d):
    """Return (HZ, HX, L): Z-checks (detect X errors), X-checks, and a Z-logical (column 0).
    Data qubit (r, c) -> index r*d + c. Plaquette (i, j), 0<=i,j<=d, touches qubits (i-1|i, j-1|j)."""
    def plaq(i, j):
        return [r * d + c for r in (i - 1, i) for c in (j - 1, j) if 0 <= r < d and 0 <= c < d]
    Z, X = [], []
    for i in range(d + 1):
        for j in range(d + 1):
            bulk = 1 <= i <= d - 1 and 1 <= j <= d - 1
            is_z = (i + j) % 2 == 0
            if bulk:
                (Z if is_z else X).append(plaq(i, j))
            elif (i in (0, d)) and 1 <= j <= d - 1 and is_z:
                Z.append(plaq(i, j))
            elif (j in (0, d)) and 1 <= i <= d - 1 and not is_z:
                X.append(plaq(i, j))
    def mat(rows):
        H = np.zeros((len(rows), d * d), dtype=np.uint8)
        for a, q in enumerate(rows):
            H[a, q] = 1
        return H
    HZ, HX = mat(Z), mat(X)
    L = np.zeros(d * d, dtype=np.uint8)
    L[[r * d for r in range(d)]] = 1          # Z on column 0
    return HZ, HX, L

def gf2_rank(A):
    A = A.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = np.nonzero(A[r:, c])[0]
        if len(piv) == 0:
            continue
        A[[r, r + piv[0]]] = A[[r + piv[0], r]]
        for i in np.nonzero(A[:, c])[0]:
            if i != r:
                A[i] ^= A[r]
        r += 1
        if r == A.shape[0]:
            break
    return r

def check_code(d):
    HZ, HX, L = rotated_surface_code(d)
    n = d * d
    assert HZ.shape[0] == HX.shape[0] == (n - 1) // 2
    assert not ((HZ.astype(int) @ HX.T) % 2).any(), "stabilizers must commute"
    assert not ((HX.astype(int) @ L) % 2).any(), "Z-logical must commute with X-checks"
    assert gf2_rank(HZ) == HZ.shape[0] and gf2_rank(HX) == HX.shape[0]
    assert gf2_rank(np.vstack([HZ, L])) == HZ.shape[0] + 1, "logical not a stabilizer"
    return HZ, HX, L

def make_decoder(HZ, L):
    # uniform weights: for iid noise MWPM is independent of p, so the decoder is held fixed across p and p'
    return pymatching.Matching.from_check_matrix(HZ, faults_matrix=L.reshape(1, -1))

def fails(x, HZ, L, m):
    """x: (shots, n) uint8 X-error patterns -> bool array, True where decoding leaves a logical error."""
    syn = (x.astype(np.int32) @ HZ.T.astype(np.int32)) % 2
    return ((x.astype(np.int32) @ L) % 2).astype(bool) ^ m.decode_batch(syn.astype(np.uint8))[:, 0].astype(bool)

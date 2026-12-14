"""Exact failing-weight enumerator of the d = 5 rotated code under code-capacity noise with the PyMatching decoder used
everywhere (all 2^25 configurations).  P_L(p) = sum_w F_w p^w (1-p)^(25-w), evaluated in exact rational arithmetic.
-> results/exact5.json"""
import json, time
import numpy as np
from surface import check_code, make_decoder
d = 5; n = 25; HZ, _, L = check_code(d); mt = make_decoder(HZ, L); t0 = time.perf_counter()
F = np.zeros(n + 1, np.int64); B = 1 << 20
bits = (np.arange(B, dtype=np.int64)[:, None] >> np.arange(20)) & 1
for hi in range(1 << (n - 20)):
    x = np.hstack([bits, np.broadcast_to((hi >> np.arange(n - 20)) & 1, (B, n - 20))]).astype(np.uint8)
    syn = (x.astype(np.int32) @ HZ.T.astype(np.int32) % 2).astype(np.uint8)
    f = ((x.astype(np.int32) @ L) % 2).astype(bool) ^ mt.decode_batch(syn)[:, 0].astype(bool)
    F += np.bincount(x[f].sum(1), minlength=n + 1)
from fractions import Fraction
def PL(p):
    p = Fraction(p); return float(sum(int(F[w]) * p**w * (1 - p)**(n - w) for w in range(n + 1)))
out = dict(F=F.tolist(), P={str(p): PL(p) for p in (0.001, 0.003, 0.005, 0.01, 0.02, 0.05, 0.06)}, sec=time.perf_counter() - t0)
print(out); json.dump(out, open("results/exact5.json", "w"), indent=1)

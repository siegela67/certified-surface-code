"""Experiment 7 (final review, Theorem 2'): for q != p, is the candidate family complete?
Candidates: k*-subsets of boundary-to-boundary paths of length d and d+1 (what PhenoContext uses for P_min).
Exhaustive check: decode EVERY subset of size 1..k* and compare the failing sets with the failing candidates, as sets.
d = 3, 5; q/p in {1, 2, 1/2}; p in {0.001, 0.005, 0.01} (the weights, hence the decoder, depend on p when q != p)."""
import itertools, json, time
import numpy as np
from pheno import Pheno, simple_paths_upto

def decode_sets(ph, sets, k):
    fail = np.zeros(len(sets), bool)
    for i in range(0, len(sets), 200_000):
        idx = np.asarray(sets[i:i + 200_000]).reshape(-1, k); x = np.zeros((len(idx), ph.N), np.uint8)
        x[np.repeat(np.arange(len(idx)), k), idx.ravel()] = 1
        fail[i:i + len(idx)] = ph.fails(x)
    return fail

out = []
for d in (3, 5):
    for qr in (1.0, 2.0, 0.5):
        for p in (0.001, 0.005, 0.01):
            t0 = time.perf_counter(); ph = Pheno(d, p=p, q=p * qr); ks = ph.ks
            P = simple_paths_upto(*ph.graph(), d + 1)
            cand = sorted({s for g in list(P[d]) + list(P[d + 1]) for s in itertools.combinations(sorted(g), ks)})
            cf = decode_sets(ph, cand, ks); cand_fail = {cand[i] for i in np.nonzero(cf)[0]}
            row = dict(d=d, q_over_p=qr, p=p, N=ph.N, k=ks, candidates=len(cand), candidates_failing=len(cand_fail))
            for k in range(1, ks + 1):
                allk = list(itertools.combinations(range(ph.N), k)); F = decode_sets(ph, allk, k)
                failing = {allk[i] for i in np.nonzero(F)[0]}
                row[f"all_size{k}"] = len(allk); row[f"failing_size{k}"] = len(failing)
                if k == ks:
                    row["failing_not_candidate"] = len(failing - cand_fail)
                    row["candidate_set_equals_exhaustive"] = failing == cand_fail
            row["sec"] = round(time.perf_counter() - t0, 1)
            print(row, flush=True); out.append(row)
            json.dump(out, open("results/exp7_pheno_census.json", "w"), indent=1)
print("done")

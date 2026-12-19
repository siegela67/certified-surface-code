# Certified logical failure rates for the surface code under code-capacity noise

Code and data for the paper "Geometry-Based Importance Sampling for Ultra-Low Logical Error Rates in Quantum Surface Codes". The estimator returns a finite-sample confidence interval for the logical failure probability P_L of the rotated surface code with minimum-weight matching (PyMatching). Errors are independent X flips on data qubits, and syndrome measurements are perfect. The interval stays valid under adaptive sampling and stopping.

## Setup

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

The paper's results were produced with Python 3.13.3, NumPy 2.5.5, SciPy 1.18.1, PyMatching 2.4.0 and Matplotlib 3.11.2, on an Apple M1 (arm64). Every run records its versions in its JSON output (`env`).

## Quick start

```python
import numpy as np
from certify import certify

r = certify(d=11, p=1e-3, eps=0.1, delta=0.05, rng=np.random.default_rng(0))
print(r["status"], r["L"], r["U"], r["P_mid"])   # 95% interval, midpoint within 10% on the coverage event
```

## Reproducing the paper

Run every command from the repository root. Each one writes to `results/`, and the copies committed there are the files the paper reports. Times are single-process times on the M1.

| Paper item | Command | Output | Time |
|---|---|---|---|
| Exact P_L at d = 5 (all 2^25 configurations) | `python exact5.py` | `exact5.json` | ~1 min |
| Coverage at d = 5: 1,200 runs at nominal 95% and 1,200 at 50% | `python exp7_coverage5.py` | `exp7_coverage5.json` | |
| Statistical witness bounds at d = 21 (J = 2 and J = 3) | `python exp7_witness21.py 2`, `python exp7_witness21.py 3` | `exp7_witness21_J{2,3}.json` | 3 min, 43 min |
| Reference intervals (ε = 0.02) for the splitting comparison | `python exp7_certify.py ref` | `exp7_certify_ref.json` | minutes |
| Certified runs at the 10% target (4 cells × 10 replicates) | `python exp7_certify.py matched` | `exp7_certify_matched.json` | ~5 min |
| d = 51 and d = 21 runs at the 5% target (Table 1) | `python exp7_certify.py anchors` | `exp7_certify_anchors.json` | ~35 min |
| Splitting (3 chain lengths × 10 replicates per cell) | `python exp7_split.py 11 0.001`, `15 0.001`, `21 0.001`, `21 0.01` | `exp7_split_{d}_{p}.json` | 22–50 min each |
| Solo splitting timings (Appendix A) | `python exp7_split_calib.py` | `exp7_split_calib.json` | ~10 min |
| Exhaustive check at d = 3 (all 512 patterns): exact decomposition of P_L, level assignments vs independent path enumeration, coverage over 6,000 runs | `python exp8_d3.py 500 \| tee results/exp8_log_d3.txt` | `exp8_d3.json`, `exp8_log_d3.txt` | ~4 min |
| Direct Monte Carlo (10^7 draws) vs the certified estimator at d = 5, p = 0.01 | `python exp8_d5_mc.py \| tee results/exp8_log_d5_mc.txt` | `exp8_d5_mc.json`, `exp8_log_d5_mc.txt` | ~10 s |
| Additional check, not in the paper: residual-bound cross-check by raising the cutoff J = 1 → 2 at d = 7, p = 0.02 (four certified runs at ε = 0.10 and 0.05, plus a direct Monte Carlo reference) | `python exp10_cutoff.py \| tee results/exp10_cutoff_log.txt` | `exp10_cutoff.json`, `exp10_cutoff_log.txt` | ~35 s |
| Same check: level 2 alone (20,000 draws), giving both sides of L₂ ≤ R₁ ≤ U₂ + B₂ | `python exp10_level2.py > results/exp10_level2_log.txt` | `exp10_level2.json`, `exp10_level2_log.txt` | ~1 s |
| Phenomenological tie census (Section 5) | `python exp7_pheno_census.py` | `exp7_pheno_census.json` | ~2 min |
| Summary tables and figure | `python analyze7.py` | `exp7_analysis.txt`, `fig13_exp7_split.png` | seconds |

Order matters in two places:
- `exp7_certify.py matched` and `anchors` read the witness bounds, so run `exp7_witness21.py` first.
- `exp7_coverage5.py` and `exp8_d5_mc.py` read `exact5.json`, so run `exact5.py` first.
- `exp10_cutoff.py` and `exp10_level2.py` read the committed `results/tight_bound.json` (deterministic distinct-witness bounds at d = 5, 7), used only as a reference value.

`results/exp7_analysis.txt` collects the numbers quoted in the paper. These include sample counts per level, full-precision endpoints, residual bounds and their split into sampled and deterministic parts, seeds, and timings.

### Seeds and reproducibility

Every script fixes its seeds and records them per run:
- certified runs: 71000 + 100·d + replicate (matched); 73000 + d (reference); 74000–74002 (d = 51); 75000 (d = 21, p = 0.01);
- witness bounds: 7000 + J;
- coverage: 76000 + 1000·(1000p) + 500·[δ = 0.5] + replicate;
- d = 3 check: coverage runs 100000 + 1000·(4·i_p + 2·J + [δ = 0.5]) + replicate (100000–111499, all distinct); fixed-sample level checks 82000 + i_p and 83000 + i_p;
- d = 5 Monte Carlo comparison: 84000 (direct Monte Carlo), 84100–84109 (certified runs);
- cutoff cross-check at d = 7: 101000–101003 (certified runs A–D), 101100 (direct Monte Carlo), 101200 (level 2 alone);
- splitting: 10000·d + 10⁵·p + 100·(steps/4000) + replicate.

Reruns will not reproduce the sample counts or endpoints bit for bit. The certifier sends each new batch to the level with the largest interval width per measured second of sampling. Allocation therefore depends on wall-clock timing, which varies between machines and between runs. This does not affect validity: the timing does not depend on future samples, so allocation stays predictable and the coverage guarantee holds. Expect the same intervals up to sampling variation, and similar sample counts.

## Files

| File | Contents |
|---|---|
| `surface.py` | Rotated surface code, PyMatching decoder, failure check |
| `paths.py`, `pathdp.py` | Matching graph, layers, shortest-path DAG and its dynamic programs |
| `chains.py` | Exact count A_k* of distinct minimum-weight failing subsets ("chains") |
| `windowpaths.py` | Counting and uniform sampling of simple boundary-to-boundary paths of length d + 2j (window DP) |
| `multilevel.py` | Level samplers (union-of-events importance sampling) and level definitions |
| `bound.py` | Deterministic residual bound (path-count binomial tail) |
| `stat_bound.py` | Statistical witness bound (distinct subsets, inverse-multiplicity weights, betting upper bound) |
| `ci.py` | Betting confidence sequences for bounded means |
| `certify.py` | The certified estimator: pilot, allocation, stopping rule, interval. `J_fixed=0` samples level 0 only (used at d = 3) |
| `splitting.py` | Bravyi–Vargo splitting with Metropolis chains and Bennett acceptance ratios (comparison baseline) |
| `proposals.py` | Conditional path-event proposals used by the level samplers |
| `pheno.py` | Phenomenological-noise model (used only for the tie census) |
| `tests/` | Consistency checks against exhaustive enumeration at small d. Run with `PYTHONPATH=. python tests/test_surface.py`, and so on. |

Comments in the source sometimes refer to an internal experiment and review numbering ("Exp 6", "review §5"). These labels have no bearing on the code's behaviour.

## Citation

If you use this code, please cite the paper (citation to be added).

## License

MIT, see `LICENSE`.

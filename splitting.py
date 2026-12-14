"""Splitting / MCMC estimator of P_L for the rotated surface code under code-capacity noise, after
Bravyi & Vargo, "Simulation of rare events in quantum error correction", PRA 88, 062308 (2013), arXiv:1308.6270.
Our implementation, written for a matched comparison with the certified multilevel estimator (Experiment 7):
same code (surface.check_code), same decoder object (surface.make_decoder: PyMatching, uniform weights, so the
failing set does not depend on p), same machine.

  P_L(p_m) = P_L(p_0) * prod_j  P_L(p_{j+1}) / P_L(p_j)

* P_L(p_0): direct Monte Carlo at a large p_0; the failing shots also give exact equilibrium starts for the chains.
* Ladder: p_{j+1} = p_j * 2^(-1/sqrt(w_j)), w_j = max(d/2, n p_j) (Bravyi-Vargo's rule), ending exactly at the target.
* pi_j(x) ~ p_j^|x| (1-p_j)^(n-|x|) 1{decoder fails on x}.  K parallel Metropolis chains, single-edge flips; a move is
  accepted if the weight test passes and the new configuration still fails (one decode per weight-accepted proposal).
  The chains at p_{j+1} start from the final states at p_j.
* Ratio: Bennett acceptance ratio with the Metropolis function, as in Bravyi-Vargo:
      Z_b / Z_a = E_a[min(1, C r)] / (C E_b[min(1, 1/(C r))]),   r(x) = pi_b(x)/pi_a(x)  (depends on |x| only),
  for any C > 0; C is iterated to C = Z_a/Z_b.
The estimate has no finite-sample guarantee: its error bar comes from replicate spread, and MCMC bias from slow mixing
is not controlled.  Diagnostics recorded per ladder step: acceptance rate, mean weight, between-chain spread of the
chain means of |x| (a Gelman-Rubin-type R-hat), and the ratio.
"""
import time
import numpy as np
from surface import check_code, make_decoder


class Code:
    def __init__(self, d):
        self.d = d; self.n = d * d; self.ks = (d + 1) // 2
        self.HZ, _, self.L = check_code(d); self.mt = make_decoder(self.HZ, self.L)
        self.HZt = self.HZ.T.astype(np.uint8).copy()          # (n, m): column of edge e
        self.Lv = self.L.astype(np.uint8)

    def syn_obs(self, x):
        xf = x.astype(np.float32)                              # BLAS; exact, counts are < 2^24
        syn = (xf @ self.HZt.astype(np.float32)).astype(np.int64) % 2
        obs = (xf @ self.Lv.astype(np.float32)).astype(np.int64) % 2
        return syn.astype(np.uint8), obs.astype(np.uint8)

    def fails_from(self, syn, obs):
        return self.mt.decode_batch(syn)[:, 0].astype(np.uint8) != obs


def ladder(d, n, p0, p_target):
    ps = [p0]
    while True:
        w = max(d / 2, n * ps[-1]); q = ps[-1] * 2 ** (-1 / np.sqrt(w))
        if q <= p_target * 1.0000001:
            ps.append(p_target); break
        ps.append(q)
    return np.array(ps)


def log_r(w, n, pa, pb):
    """log pi_b(x)/pi_a(x) for |x| = w (unnormalised)."""
    return w * np.log(pb / pa) + (n - w) * np.log((1 - pb) / (1 - pa))


def bar_ratio(wa, wb, n, pa, pb, iters=60):
    """Bennett acceptance ratio estimate of Z_b/Z_a from weight samples wa ~ pi_a, wb ~ pi_b."""
    la, lb = log_r(wa, n, pa, pb), log_r(wb, n, pa, pb)
    logC = -np.median(la)                                   # start near the right scale
    for _ in range(iters):
        num = np.mean(np.exp(np.minimum(0.0, logC + la)))
        den = np.mean(np.exp(np.minimum(0.0, -logC - lb)))
        lratio = np.log(num) - np.log(den) - logC
        new = -lratio
        if abs(new - logC) < 1e-10:
            break
        logC = new
    return float(np.exp(lratio))


def run_chain(code, x, syn, obs, p, steps, rng, record_every=1):
    """Metropolis on the failing set at rate p; K chains in parallel.  Returns final state, weights (T', K), stats."""
    K, n = x.shape; lo = np.log(p / (1 - p)); W = []; acc = 0; prop_dec = 0
    w = x.sum(1).astype(np.int64)
    for t in range(steps):
        e = rng.integers(n, size=K)
        add = x[np.arange(K), e] == 0
        lacc = np.where(add, lo, -lo)
        ok = np.log(rng.random(K)) < np.minimum(0.0, lacc)
        idx = np.nonzero(ok)[0]
        if len(idx):
            ee = e[idx]
            s2 = syn[idx] ^ code.HZt[ee]; o2 = obs[idx] ^ code.Lv[ee]
            f = code.fails_from(s2, o2); prop_dec += len(idx)
            a = idx[f]
            if len(a):
                x[a, e[a]] ^= 1; syn[a] = s2[f]; obs[a] = o2[f]
                w[a] += np.where(add[a], 1, -1); acc += len(a)
        if t % record_every == 0:
            W.append(w.copy())
    return x, syn, obs, np.array(W), dict(acc_rate=acc / (steps * K), decodes=prop_dec)


def rhat(W):
    """Gelman-Rubin potential scale reduction for the chain means of |x| (W: (T, K))."""
    T, K = W.shape
    if T < 4 or K < 2:
        return float("nan")
    m = W.mean(0); B = T * m.var(ddof=1); Wv = W.var(0, ddof=1).mean()
    if Wv == 0:
        return float("inf") if B > 0 else 1.0
    return float(np.sqrt(((T - 1) / T * Wv + B / T) / Wv))


def estimate(d, p_target, p0, N0, K, steps, rng, burn=0.2, code=None, verbose=False):
    t_start = time.perf_counter()
    code = code or Code(d); n = code.n
    t_setup = time.perf_counter() - t_start
    # stage 0: direct Monte Carlo at p0; failing shots seed the chains
    t0 = time.perf_counter(); fails_x = []; nfail = 0; done = 0
    while done < N0:
        B = min(100_000, N0 - done)
        x = (rng.random((B, n)) < p0).astype(np.uint8)
        syn, obs = code.syn_obs(x)
        F = code.fails_from(syn, obs); nfail += int(F.sum()); done += B
        if len(fails_x) < K:
            fails_x.extend(list(x[F][: K - len(fails_x)]))
    P0 = nfail / N0; t_mc = time.perf_counter() - t0
    assert len(fails_x) == K, "not enough failures at p0 to seed the chains"
    x = np.array(fails_x, np.uint8)
    syn, obs = code.syn_obs(x)
    ps = ladder(d, n, p0, p_target); b0 = int(burn * steps)
    t0 = time.perf_counter(); Ws = []; diag = []
    for j, p in enumerate(ps):
        x, syn, obs, W, st = run_chain(code, x, syn, obs, p, steps, rng)
        W = W[b0:]; Ws.append(W.ravel())
        diag.append(dict(p=float(p), acc_rate=st["acc_rate"], mean_w=float(W.mean()), rhat=rhat(W),
                         frac_w_min=float((W == code.ks).mean())))
    logP = np.log(P0); ratios = []
    for j in range(len(ps) - 1):
        r = bar_ratio(Ws[j], Ws[j + 1], n, ps[j], ps[j + 1]); ratios.append(r); logP += np.log(r)
        diag[j + 1]["ratio"] = r
    t_mcmc = time.perf_counter() - t0
    return dict(d=d, p=p_target, p0=p0, N0=N0, P0=P0, K=K, steps=steps, levels=len(ps), est=float(np.exp(logP)),
                sec_total=time.perf_counter() - t_start, sec_setup=t_setup, sec_mc=t_mc, sec_mcmc=t_mcmc,
                max_rhat=float(np.nanmax([g["rhat"] for g in diag])), diag=diag)

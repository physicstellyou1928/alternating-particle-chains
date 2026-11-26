#!/usr/bin/env python3
"""Cross-validate three independent evaluations of the alternating Riesz energy for 0 < p:
  (H) Hurwitz-zeta block sums (mpmath, analytic continuation for p <= 1, digamma at p = 1);
  (F) float64 Euler-Maclaurin version of (H) (used for the fast stress test / optimisers);
  (Lp) Laplace mixture  Gamma(p)^{-1} int_0^oo E_kappa(X) kappa^{p-1} dkappa  with E_kappa from the closed
       periodized exponential kernel (this is the identity E_f = int E_{f_kappa} dmu used in the proof);
  (D) literal ordered partial sums sum_{k<=K} (-1)^{k+1} r_k^{-p} to the right and left, with the
      average of two consecutive partial sums and Richardson extrapolation in K (only as a rough check).
Also: uniform cells reproduce 2 ell^{-p} eta(p).
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mpmath as mp
from chainlib import random_gaps, riesz_energy_mp, riesz_energy_np, riesz_energy_laplace_mp, riesz_uniform

T0 = time.time()
mp.mp.dps = 30
rng = np.random.default_rng(99)
PS = ['0.1', '0.3', '0.5', '0.65', '1', '2', '6']

# uniform cells
print("Uniform cells: Hurwitz-sum energy vs 2 ell^-p eta(p)")
for ps in PS:
    p = mp.mpf(ps)
    worst = 0
    for N in (2, 4, 10, 20):
        for ell in (mp.mpf('0.3'), mp.mpf(1), mp.mpf('7.5')):
            E = riesz_energy_mp([ell] * N, p)
            worst = max(worst, abs(E - riesz_uniform(p, ell)) / riesz_uniform(p, ell))
    print(f"  p={ps:5s} eta(p)={mp.nstr(mp.altzeta(p), 15)}  2eta={mp.nstr(2*mp.altzeta(p), 15)}  max rel err {mp.nstr(worst, 3)}")


def direct_partial(gaps, p, K):
    """literal ordered partial sums S(M) = sum_{k=1}^{M N} (-1)^{k+1} r_k^{-p} (right and left), taken at whole
    periods M = K, 2K, 4K, then Richardson-extrapolated assuming tail = c1 M^{-p} + c2 M^{-p-1} + ... (float64)."""
    g = np.asarray([float(z) for z in gaps]); N = len(g)
    Ms = [K, 2 * K, 4 * K]
    G = np.tile(g, 4 * K + 1)
    tot = 0.0
    for i in range(N):
        for dirn in (1, -1):
            seq = np.roll(G, -i) if dirn > 0 else np.roll(G[::-1], i)
            seq = seq[:4 * K * N]
            r = np.cumsum(seq)
            terms = np.where(np.arange(1, len(r) + 1) % 2 == 1, 1.0, -1.0) * r ** (-p)
            cs = np.cumsum(terms)
            S = [cs[M * N - 1] for M in Ms]
            # eliminate M^{-p}: T_j = (2^p S(2M) - S(M))/(2^p - 1) ; then eliminate M^{-p-1}
            a = 2.0 ** p
            T1 = (a * S[1] - S[0]) / (a - 1); T2 = (a * S[2] - S[1]) / (a - 1)
            b = 2.0 ** (p + 1)
            tot += (b * T2 - T1) / (b - 1)
    return tot / N


print("\nRandom cells: (H) vs (F) vs (Lp) vs (D)")
maxHF = {}; maxHL = {}; maxHD = {}
for ps in PS:
    p = float(ps)
    maxHF[ps] = 0; maxHL[ps] = 0; maxHD[ps] = 0
    for c in range(6):
        N = int(rng.choice([2, 4, 6, 8]))
        g, mode = random_gaps(rng, N)
        if mode in ('tiny_gap', 'one_big_gap', 'two_scale') and p >= 2:
            g, mode = random_gaps(rng, N, 'dirichlet')
        gaps = [mp.mpf(z) for z in g]
        EH = riesz_energy_mp(gaps, mp.mpf(ps))
        EF = riesz_energy_np(g, p)
        EL = riesz_energy_laplace_mp(gaps, mp.mpf(ps))
        ED = direct_partial(gaps, p, 16384) if N <= 8 else None
        rHF = abs(EF - float(EH)) / abs(float(EH))
        maxHF[ps] = max(maxHF[ps], rHF)
        line = f"  p={ps:5s} N={N:2d} {mode:20s} E_H={mp.nstr(EH, 16):>24s}  relF={rHF:.1e}"
        if True:
            rHL = abs(EL - EH) / abs(EH); maxHL[ps] = max(maxHL[ps], float(rHL))
            rHD = abs(ED - float(EH)) / abs(float(EH)); maxHD[ps] = max(maxHD[ps], rHD)
            line += f"  relLaplace={mp.nstr(rHL, 2)}  relDirect={rHD:.1e}"
        print(line); sys.stdout.flush()
print("\nmax relative discrepancies per p:")
for ps in PS:
    print(f"  p={ps:5s}: |F-H|/H={maxHF[ps]:.2e}  |Lp-H|/H={maxHL[ps]:.2e}  |D-H|/H={maxHD[ps]:.2e}")
print(f"time {time.time()-T0:.1f}s")

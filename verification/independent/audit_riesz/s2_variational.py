#!/usr/bin/env python3
"""High-precision (mpmath, 60 digits) checks of the variational structure in the proof of Theorem 3.

For random cells and kappa:
 1. G_ij = K(x_i - x_j) (periodized e^{-k|t|}); M = matrix of the quadratic form
    v -> sum_gaps (1/4)[tanh(k d/2)(v_i+v_{i+1})^2 + coth(k d/2)(v_i - v_{i+1})^2].
    Check M G = I.  (Then sup_v {2 s.v - v^T M v} = s^T M^{-1} s = s^T G s = Q: the variational formula.)
 2. u = G s (nodal values of the maximizer).  Check gap contributions s_i(u_i-u_{i+1}) - gapmin_i <= tanh(k d_i/2),
    sum of contributions = Q, and Q <= sum tanh(k d_i/2).
 3. E = 1 - Q/N agrees with a literal brute-force image sum (mp.nsum) for a few cells.
 4. Sharp-interface identity of the 'Relation to sharp-interface results' paragraph:
    4Q = 2 k L - k^2 <h, K*h>,  h = +-1 step field with h' = 2 sum s_i delta_{x_i}  (h=+1 on (x_{2k},x_{2k+1})).
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mpmath as mp
from chainlib import random_gaps, exp_energy_mp

mp.mp.dps = 60
rng = np.random.default_rng(20261126)
T0 = time.time()


def Kfun(tau, kap, L):
    tau = tau % L
    return (mp.exp(-kap * tau) + mp.exp(-kap * (L - tau))) / (-mp.expm1(-kap * L))


def Phi(tau, kap):  # Phi'' = e^{-k|tau|}, Phi(0)=Phi'(0)=0
    a = abs(tau)
    return (kap * a + mp.expm1(-kap * a)) / kap ** 2


def hKh(x, L, kap, tol=mp.mpf(10) ** -50):
    """<h, K*h> over one period, via images of the full-line kernel and the double antiderivative Phi."""
    N = len(x)
    ivs = [(x[i], x[i + 1] if i + 1 < N else L, 1 if i % 2 == 0 else -1) for i in range(N)]
    nmax = int(mp.ceil(-mp.log(tol) / (kap * L))) + 2
    tot = mp.mpf(0)
    for (a1, a2, ha) in ivs:
        for (b1, b2, hb) in ivs:
            for n in range(-nmax, nmax + 1):
                c1, c2 = b1 + n * L, b2 + n * L
                tot += ha * hb * (Phi(a2 - c1, kap) - Phi(a1 - c1, kap) - Phi(a2 - c2, kap) + Phi(a1 - c2, kap))
    return tot


worst = {'MG-I': mp.mpf(0), 'gap_excess': mp.mpf(-1), 'sumcontrib-Q': mp.mpf(0), 'Q-sumtanh': mp.mpf(-1e9),
         'brute': mp.mpf(0), 'sharp': mp.mpf(0)}
ncells = 0
for trial in range(240):
    N = int(rng.choice([2, 4, 6, 8, 10, 12]))
    g, mode = random_gaps(rng, N)
    ell = 10 ** rng.uniform(-1, 1)
    kap = mp.mpf(10 ** rng.uniform(-1.5, 1.2))
    gaps = [mp.mpf(z) * ell for z in g]
    x = [mp.mpf(0)]
    for z in gaps[:-1]:
        x.append(x[-1] + z)
    L = mp.fsum(gaps)
    s = [1 if i % 2 == 0 else -1 for i in range(N)]
    G = mp.matrix(N, N)
    for i in range(N):
        for j in range(N):
            G[i, j] = Kfun(x[i] - x[j], kap, L)
    M = mp.matrix(N, N)
    for i in range(N):
        th = mp.tanh(kap * gaps[i] / 2); ct = 1 / th
        a, b = i, (i + 1) % N
        # (1/4)[th (va+vb)^2 + ct (va-vb)^2]
        if a == b:
            raise RuntimeError
        M[a, a] += (th + ct) / 4; M[b, b] += (th + ct) / 4
        M[a, b] += (th - ct) / 4; M[b, a] += (th - ct) / 4
    R = M * G
    err = max(abs(R[i, j] - (1 if i == j else 0)) for i in range(N) for j in range(N))
    # relative to condition: scale by norms
    worst['MG-I'] = max(worst['MG-I'], err)
    u = G * mp.matrix(s)
    Q = sum(s[i] * u[i] for i in range(N))
    contrib_sum = mp.mpf(0)
    for i in range(N):
        th = mp.tanh(kap * gaps[i] / 2)
        v, w = u[i], u[(i + 1) % N]
        c = s[i] * (v - w) - (th * (v + w) ** 2 + (v - w) ** 2 / th) / 4
        contrib_sum += c
        worst['gap_excess'] = max(worst['gap_excess'], c - th)
    worst['sumcontrib-Q'] = max(worst['sumcontrib-Q'], abs(contrib_sum - Q))
    sumtanh = mp.fsum(mp.tanh(kap * z / 2) for z in gaps)
    worst['Q-sumtanh'] = max(worst['Q-sumtanh'], Q - sumtanh)
    E, Q2, _ = exp_energy_mp(gaps, kap)
    assert abs(Q2 - Q) < mp.mpf(10) ** -40 * max(1, abs(Q)), (Q, Q2)
    if trial < 25 and (-mp.log(mp.mpf(10) ** -55) / kap) / L * N < 20000:
        worst.setdefault('n_brute', 0); worst['n_brute'] += 1
        # literal definition: directional alternating sums over all images (mp.nsum)
        tot = mp.mpf(0)
        for i in range(N):
            def term_right(k, i=i):
                k = int(k)
                j = i + k
                xj = x[j % N] + (j // N) * L
                return (-1) ** (k + 1) * mp.exp(-kap * (xj - x[i]))
            def term_left(k, i=i):
                k = int(k)
                j = i - k
                xj = x[j % N] + (j // N) * L
                return (-1) ** (k + 1) * mp.exp(-kap * (x[i] - xj))
            # finite sums up to where terms < 1e-55
            K = int(mp.ceil((-mp.log(mp.mpf(10) ** -55) / kap) / L * N)) + N
            tot += mp.fsum(term_right(k) for k in range(1, K)) + mp.fsum(term_left(k) for k in range(1, K))
        Eb = tot / N
        worst['brute'] = max(worst['brute'], abs(Eb - E))
    nm = int(mp.ceil(-mp.log(mp.mpf(10) ** -50) / (kap * L))) + 2
    if nm * N * N <= 20000:
        worst.setdefault('n_sharp', 0); worst['n_sharp'] += 1
        H = hKh(x, L, kap)
        worst['sharp'] = max(worst['sharp'], abs(4 * Q - (2 * kap * L - kap ** 2 * H)))
    ncells += 1

print(f"cells tested: {ncells}")
for kname, val in worst.items():
    print(f"  worst {kname:14s}: {mp.nstr(val, 5) if not isinstance(val, int) else val}")
ok = (worst['MG-I'] < mp.mpf(10) ** -30 and worst['gap_excess'] <= mp.mpf(10) ** -40 and
      worst['sumcontrib-Q'] < mp.mpf(10) ** -30 and worst['Q-sumtanh'] <= 0 and worst['brute'] < mp.mpf(10) ** -45
      and worst['sharp'] < mp.mpf(10) ** -30)
print("ALL OK" if ok else "CHECK FAILED", f" ({time.time()-T0:.1f}s)")

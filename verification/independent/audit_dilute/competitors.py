#!/usr/bin/env python3
"""Context checks for the 'onset in [b_d, 4]' statement and a precision check.

(a) Arb certification of the bracket 2.47416700 < b_d < 2.47416702 where b_d = s^2 and s is the
    positive zero of J(s) = s V'(s) - V(s), V(s) = sum_{m in Z} (-1)^m e^{-s^2 m^2}
    (definition read from notes/chain-stability.md); e(h) = 1 - V(h).
(b) collapsed-dimer ('insertion') competitor in the d->0 limit, per particle 1 - (M/N) V(Nh/M),
    minimised over even M < N, for the b and N used in the stress test.
(c) mpmath check that the deletion cost at N=2, L=8, d=D is > 2/3 (float showed 0.666667 == 2/3).
(d) large-N probe by phase mixing: lower convex hull of {(0,1)} U {(l, E_n(l))}, n = 2,4,6,
    E_n(l) = min energy per particle over n-site cells with mean spacing l (multistart), compared
    with e(h) at h = sqrt(b).  A hull value below e(h) would mean uniform loses for large N.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
import numpy as np
from flint import arb, ctx, fmpq
import mpmath as mp
from scipy.optimize import minimize
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from my_chain import e_unif, H_img
from stress_min import obj

ctx.prec = 200


def J_arb(b):
    s = b.sqrt()
    V = arb(1); Vp = arb(0)
    for m in range(1, 40):
        t = (-(s * s * m * m)).exp()
        V += 2 * (-1) ** m * t
        Vp += 2 * (-1) ** m * (-2 * s * m * m) * t
    return s * Vp - V


print("=== (a) b_d bracket ===")
lo = arb(fmpq(247416700, 10 ** 8)); hi = arb(fmpq(247416702, 10 ** 8))
Jl, Jh = J_arb(lo), J_arb(hi)
print("J(sqrt 2.47416700) =", Jl.str(8), "  J(sqrt 2.47416702) =", Jh.str(8))
print("sign change certified:", (Jl > 0 and Jh < 0) or (Jl < 0 and Jh > 0))
mp.mp.dps = 40
V = lambda s: 1 + 2 * mp.nsum(lambda m: (-1) ** int(m) * mp.e ** (-(s * m) ** 2), [1, mp.inf])
Jm = lambda s: s * mp.diff(V, s) - V(s)
sd = mp.findroot(Jm, 1.573)
print("b_d (mpmath) =", mp.nstr(sd ** 2, 15))

print("=== (b) collapsed-dimer competitor (d->0 limit): min_M [1-(M/N)V(Nh/M)] - e(h) ===")
Vf = lambda t: 1 - e_unif(t)
for b in [1.0, 2.0, 2.4, 2.6, 2.8, 3.0, 3.5, 3.9, 4.0, 4.2, 5.0]:
    h = np.sqrt(b)
    row = []
    for N in [2, 4, 6, 8, 10, 12, 16, 20]:
        best = min([1.0] + [1 - (M / N) * Vf(N * h / M) for M in range(2, N, 2)])
        row.append(best - e_unif(h))
    print(f"  b={b:4.1f}: " + " ".join(f"{x:+.2e}" for x in row))
print("  (columns N = 2,4,6,8,10,12,16,20; negative => competitor beats uniform)")

print("=== (c) precision: N=2 cell, L=8, d=D ===")
mp.mp.dps = 60
Dm = mp.sqrt(mp.log(3))
Lm = mp.mpf(8)
fm = lambda r: mp.e ** (-r * r)
cost = 2 * fm(Dm) + 2 * mp.nsum(lambda k: fm(k * Lm - Dm) + fm(k * Lm + Dm) - 2 * fm(k * Lm), [1, mp.inf])
print("  cost - 2/3 =", mp.nstr(cost - mp.mpf(2) / 3, 10), "(> 0: the float flag was rounding)")

print("=== (d) phase-mixing hull probe ===")
rng = np.random.default_rng(3)


def E_n(n, ell, nst=60):
    L = n * ell
    best = e_unif(ell)
    for _ in range(nst):
        z0 = np.log(rng.dirichlet(np.full(n, rng.choice([0.3, 1.0, 3.0]))) + 1e-300)
        r = minimize(obj, z0, args=(L,), jac=True, method='L-BFGS-B', options=dict(maxiter=5000, gtol=1e-11))
        z = r.x - r.x.max(); p = np.exp(z); p /= p.sum()
        best = min(best, H_img(L * p) / n)
    return best


ells = np.concatenate([np.linspace(0.05, 1.0, 39), np.linspace(1.02, 3.0, 100)])
pts = [(0.0, 1.0)]
nonuni = []
for ell in ells:
    eu = e_unif(ell)
    En = min(E_n(n, ell) for n in (2, 4, 6))
    pts.append((ell, En))
    if En < eu - 1e-10:
        nonuni.append((ell, En - eu))
print(f"  ell values with a non-uniform small-cell phase below uniform: "
      f"{len(nonuni)}; largest such ell = {max([x for x, _ in nonuni], default=None)}")
P = np.array(pts)


def hull_at(x, P):
    best = np.inf
    for i in range(len(P)):
        for j in range(len(P)):
            if P[i, 0] <= x <= P[j, 0] and P[j, 0] > P[i, 0]:
                lam = (x - P[i, 0]) / (P[j, 0] - P[i, 0])
                best = min(best, (1 - lam) * P[i, 1] + lam * P[j, 1])
    return best


for b in [2.0, 2.4, 2.47, 2.48, 2.6, 2.8, 3.0, 3.5, 3.9]:
    h = np.sqrt(b)
    Pb = np.vstack([P[P[:, 0] < h], [[h, e_unif(h)]], P[P[:, 0] > h]])
    hv = hull_at(h, Pb)
    print(f"  b={b:4.2f}: hull(h) - e(h) = {hv - e_unif(h):+.3e}")

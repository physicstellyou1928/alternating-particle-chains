#!/usr/bin/env python3
"""Floating-point checks of Section 2 and Section 4 of en/dilute-crystallization.md.

(1) Hessian bound: (1/2)H_M''[v,v] >= (1-R) sum f''(d_j) v_j^2 on [D,oo)^M (period varies).
    - validate the analytic gap-Hessian against finite differences of H;
    - random + adversarial minimisation of lambda_min(W^{-1/2} (H''/2) W^{-1/2}), W = diag f''(d_j).
(2) Jensen bound H_M(d) >= M e(s) + 2(1-R) sum F(d_j; s) on [D,oo)^M.
(3) Full chain for h >= 2: iterative deletion of a shortest gap < D at fixed L, then
    H_N(X) >= H_M(Y) + (N-M)/3   and
    H_N(X) - N e(h) >= (N-M)(1/3 - mu(h)) + 2(1-R) sum_j F(d'_j; s).
"""
import os, sys, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
from scipy.optimize import minimize, brentq
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from my_chain import f, f1, f2, H_gap, H_img, H_any, hessian_half, delete_pair, e_unif, e_unif_d1, mu

rng = np.random.default_rng(7)
D = np.sqrt(np.log(3.0))
R = 0.9638533724420694  # certified in certify_constants.py: R in [0.96385337244206943387 +/- 4e-26]


def F(t, s):
    return f(t) - f(s) - f1(s) * (t - s)


def lam_min(d):
    Hh = hessian_half(d)
    w = 1.0 / np.sqrt(f2(np.asarray(d)))
    A = Hh * w[:, None] * w[None, :]
    return np.linalg.eigvalsh(A)[0]


def part1():
    print("=== (1) Hessian bound ===")
    # finite-difference validation
    errs = []
    for M in (2, 4, 6):
        d = D + rng.uniform(0, 1.5, M)
        Hh = hessian_half(d)
        eps = 1e-4
        Hfd = np.zeros((M, M))
        for a in range(M):
            for b in range(M):
                ea = np.zeros(M); ea[a] = eps
                eb = np.zeros(M); eb[b] = eps
                Hfd[a, b] = (H_gap(d + ea + eb) - H_gap(d + ea - eb) - H_gap(d - ea + eb) + H_gap(d - ea - eb)) / (4 * eps * eps)
        errs.append(np.abs(Hh - 0.5 * Hfd).max())
    print(f"  max |analytic (1/2)H'' - FD/2| = {max(errs):.2e}")
    worst = (np.inf, None)
    for _ in range(3000):
        M = int(rng.choice([2, 4, 6, 8, 10, 12]))
        mode = rng.integers(0, 3)
        if mode == 0:
            d = D + rng.exponential(0.3, M)
        elif mode == 1:
            d = D + rng.uniform(0, 3, M)
        else:
            d = np.full(M, D) + rng.uniform(0, 1e-3, M)
        lm = lam_min(d)
        if lm < worst[0]:
            worst = (lm, d)
    print(f"  random: min lambda = {worst[0]:.6f} (1-R = {1-R:.6f}) at M={len(worst[1])}, d-D max={np.max(worst[1]-D):.3g}")
    # adversarial
    best = (np.inf, None)
    for M in (2, 4, 6, 8, 10):
        for st in range(6):
            w0 = rng.normal(0, 0.5, M)
            fun = lambda w: lam_min(D + 5.0 * np.sin(w) ** 2)  # gaps capped at D+5 < RCUT=9 (truncation-safe)
            res = minimize(fun, w0, method='Nelder-Mead', options=dict(maxiter=3000, xatol=1e-8, fatol=1e-12))
            if res.fun < best[0]:
                best = (res.fun, D + 5.0 * np.sin(res.x) ** 2)
        print(f"  adversarial M={M}: running min lambda {best[0]:.6f} at d-D = {np.round(best[1]-D,5)}", flush=True)
    print(f"  overall adversarial min lambda = {best[0]:.6f} vs claimed lower bound 1-R = {1-R:.6f}; "
          f"(e''(D)/(2f''(D)) = {0.0920401638818/(2*f2(D)):.6f})")
    return worst[0], best[0]


def part2():
    print("=== (2) Jensen bound on [D,oo)^M ===")
    minslack = np.inf
    for _ in range(3000):
        M = int(rng.choice([2, 4, 6, 8, 10, 12, 20]))
        d = D + rng.exponential(rng.choice([0.05, 0.5, 2.0]), M)
        s = d.mean()
        lhs = H_img(d)
        rhs = M * e_unif(s) + 2 * (1 - R) * np.sum(F(d, s))
        minslack = min(minslack, lhs - rhs)
    print(f"  min (H_M - M e(s) - 2(1-R) sum F) over 3000 random cells: {minslack:.3e} (must be >= 0)")
    return minslack


def deletion_chain(d):
    d = list(d)
    L = sum(d)
    H0 = H_img(d)
    cur = d
    while len(cur) > 0 and min(cur) < D:
        k = int(np.argmin(cur))
        cur = delete_pair(cur, k)
    return H0, cur


def part3():
    print("=== (3) full chain, h >= 2 ===")
    hs = [2.0, 2.01, 2.05, 2.2, 2.5, 3.0, 4.0]
    out = {}
    for h in hs:
        e_h, mu_h = e_unif(h), mu(h)
        min_a = np.inf; min_b = np.inf; min_excess = np.inf; ndel = 0; nM0 = 0
        for _ in range(1500):
            N = int(rng.choice([2, 4, 6, 8, 10, 12, 16, 24, 30]))
            L = N * h
            mode = rng.integers(0, 4)
            if mode == 0:
                w = rng.dirichlet(np.full(N, 0.3))
            elif mode == 1:
                w = rng.dirichlet(np.full(N, 3.0))
            elif mode == 2:
                w = np.full(N, 1.0 / N) * (1 + rng.normal(0, 0.05, N)); w = np.abs(w); w /= w.sum()
            else:
                w = rng.dirichlet(np.full(N, 1.0))
                m = rng.integers(1, N // 2 + 1)
                idx = rng.choice(N, size=m, replace=False)
                w[idx] = (D / L) * rng.uniform(0.2, 1.0, size=m)
                w /= w.sum()
            d = np.maximum(w * L, 1e-12)
            H0, Y = deletion_chain(d)
            M = len(Y)
            HY = H_any(Y)
            a = H0 - (HY + (N - M) / 3.0)
            if M > 0:
                s = L / M
                rhs = (N - M) * (1 / 3 - mu_h) + 2 * (1 - R) * np.sum(F(np.array(Y), s))
            else:
                nM0 += 1
                rhs = N * (1 / 3 - mu_h)
            b = (H0 - N * e_h) - rhs
            min_a = min(min_a, a); min_b = min(min_b, b)
            min_excess = min(min_excess, H0 - N * e_h)
            ndel += (M < N)
        out[h] = (min_a, min_b, min_excess)
        print(f"  h={h:5.2f}: min[H_N-H_M-(N-M)/3]={min_a:.3e}  min[slack of (3)]={min_b:.3e}  "
              f"min[H_N-N e(h)]={min_excess:.3e}  (cells with deletions {ndel}, with M=0 {nM0}, mu(h)={mu_h:.6f})",
              flush=True)
    # threshold of the proof technique: mu(h*) = 1/3
    hstar = brentq(lambda h: mu(h) - 1 / 3, 1.9, 2.0, xtol=1e-14)
    print(f"  proof-technique limit: mu(h*) = 1/3 at h* = {hstar:.10f}, b* = h*^2 = {hstar**2:.10f}")
    return out


if __name__ == '__main__':
    t0 = time.time()
    part2()
    part3()
    part1()
    print(f"total {time.time()-t0:.1f}s")

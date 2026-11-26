#!/usr/bin/env python3
"""Floating-point stress test of the deletion lemma (Section 3 of en/dilute-crystallization.md).

(a) cross-check of the two energy formulas (gap series vs images);
(b) random cells: cost H(X)-H(Y) of deleting the endpoints of a shortest gap d<=D, L>=4,
    plus the exact decomposition cost = 2f(d) + 2 sum_k[f(kL-d)+f(kL+d)-2f(kL)] + 2B_l + 2B_r,
    with B_l, B_r computed directly from the alternating site sequences on each side;
    the bounds B>=0 (d in [1/2,D]) and B >= -d(sqrt(2/e)-2d e^{-d^2}) (d<1/2);
(c) adversarial minimisation of the cost over cells whose deleted gap is the shortest.
"""
import os, sys, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from my_chain import f, H_gap, H_img, delete_pair, H_any

rng = np.random.default_rng(20261126)
D = np.sqrt(np.log(3.0))
C2E = np.sqrt(2.0 / np.e)


def g(dd, s):
    return f(s) - f(s + dd)


def side_sums(d, k):
    """B_l, B_r and the self part for deleting endpoints of gap k (direct from definitions)."""
    d = np.asarray(d, float)
    N = len(d)
    L = d.sum()
    x = np.concatenate([[0.0], np.cumsum(d)[:-1]])
    sig = (-1.0) ** np.arange(N)
    p, q = k, (k + 1) % N
    if N == 2:
        kk = np.arange(1, 40)
        dd = d[k]
        return 2 * f(dd) + 2 * np.sum(f(kk * L - dd) + f(kk * L + dd) - 2 * f(kk * L)), 0.0, 0.0, True, np.inf
    xp = x[p]
    xq = xp + d[k]
    sp_ = sig[p]
    # all remaining sites in images
    R = int(np.ceil(12.0 / L)) + 2
    pts = []
    for kk in range(-R, R + 1):
        for i in range(N):
            if i in (p, q):
                continue
            pts.append((x[i] + kk * L, sig[i]))
    pts = np.array(pts)
    right = pts[pts[:, 0] > xq]
    left = pts[pts[:, 0] < xp]
    right = right[np.argsort(right[:, 0])]
    left = left[np.argsort(-left[:, 0])]
    sr = right[:, 0] - xq
    sl = xp - left[:, 0]
    # parity claims: first site on each side opposite to nearer endpoint, then alternating
    sq = -sp_
    par_ok = True
    if len(sr):
        par_ok &= right[0, 1] == -sq and np.all(right[1:, 1] == -right[:-1, 1])
        par_ok &= left[0, 1] == -sp_ and np.all(left[1:, 1] == -left[:-1, 1])
    dd = d[k]
    Br = np.sum((-1.0) ** np.arange(len(sr)) * g(dd, sr)) if len(sr) else 0.0
    Bl = np.sum((-1.0) ** np.arange(len(sl)) * g(dd, sl)) if len(sl) else 0.0
    kk = np.arange(1, 40)
    selfpart = 2 * f(dd) + 2 * np.sum(f(kk * L - dd) + f(kk * L + dd) - 2 * f(kk * L))
    s1min = min(sr[0], sl[0]) if len(sr) else np.inf
    return selfpart, Bl, Br, par_ok, s1min


def random_cell(N, L):
    mode = rng.integers(0, 4)
    if mode == 0:
        w = rng.dirichlet(np.full(N, 0.3))
    elif mode == 1:
        w = rng.dirichlet(np.full(N, 1.0))
    elif mode == 2:
        w = rng.dirichlet(np.full(N, 5.0))
    else:  # clustered: a few tiny gaps
        w = rng.dirichlet(np.full(N, 1.0))
        m = rng.integers(1, N // 2 + 1)
        idx = rng.choice(N, size=m, replace=False)
        w[idx] *= 10.0 ** rng.uniform(-6, -1, size=m)
        w /= w.sum()
    return np.maximum(w * L, 1e-12)


def part_a():
    print("=== (a) energy formulas cross-check ===")
    worst = 0.0
    for _ in range(300):
        N = int(rng.choice([2, 4, 6, 8, 10, 12]))
        L = rng.uniform(0.5, 30)
        d = random_cell(N, L)
        worst = max(worst, abs(H_gap(d) - H_img(d)))
    print(f"max |H_gap - H_img| over 300 random cells: {worst:.3e}")
    return worst


def part_b(ntrials=6000):
    print("=== (b) random deletion tests (L>=4, shortest gap <= D) ===")
    stats = dict(n=0, min_cost=np.inf, min_cost_hi=np.inf, min_cost_lo=np.inf, decomp_err=0.0,
                 parity_fail=0, Bhi_min=np.inf, Blo_slack_min=np.inf, s1_fail=0)
    worst_cfg = None
    t0 = time.time()
    while stats['n'] < ntrials:
        N = int(rng.choice([2, 4, 6, 8, 10, 12, 16]))
        L = rng.choice([rng.uniform(4, 6), rng.uniform(4, 40)])
        d = random_cell(N, L)
        k = int(np.argmin(d))
        dd = d[k]
        if dd > D:
            continue
        stats['n'] += 1
        Y = delete_pair(d, k)
        cost = H_img(d) - H_any(Y)
        selfpart, Bl, Br, par_ok, s1 = side_sums(d, k)
        stats['decomp_err'] = max(stats['decomp_err'], abs(cost - (selfpart + 2 * Bl + 2 * Br)))
        stats['parity_fail'] += (not par_ok)
        stats['s1_fail'] += (s1 < dd - 1e-12)
        if cost < stats['min_cost']:
            stats['min_cost'] = cost; worst_cfg = (N, L, d.copy())
        if dd >= 0.5:
            stats['min_cost_hi'] = min(stats['min_cost_hi'], cost)
            if N > 2:
                stats['Bhi_min'] = min(stats['Bhi_min'], Bl, Br)
        else:
            stats['min_cost_lo'] = min(stats['min_cost_lo'], cost)
            if N > 2:
                lb = -dd * (C2E - 2 * dd * np.exp(-dd * dd))
                stats['Blo_slack_min'] = min(stats['Blo_slack_min'], Bl - lb, Br - lb)
    for kk, v in stats.items():
        print(f"  {kk}: {v}")
    print(f"  worst cfg: N={worst_cfg[0]}, L={worst_cfg[1]:.4f}, min gap={worst_cfg[2].min():.4f}")
    print(f"  time {time.time()-t0:.1f}s")
    return stats


def cost_param(theta, N, L, dlo, dhi):
    u = theta[0]
    dd = dlo + (dhi - dlo) / (1.0 + np.exp(-u))
    z = np.concatenate([[0.0], theta[1:]]) if N > 2 else np.array([0.0])
    w = np.exp(z - z.max()); w /= w.sum()
    rest = dd + (L - N * dd) * w
    gaps = np.concatenate([[dd], rest])
    Y = delete_pair(gaps, 0)
    return H_img(gaps) - H_any(Y), gaps


def part_c():
    print("=== (c) adversarial minimisation of the deletion cost ===")
    out = []
    for L in [4.0, 4.5, 5.0, 6.0, 8.0, 12.0, 2.0, 3.0]:
        for N in [2, 4, 6, 8, 10]:
            for rng_name, (dlo_fac, dhi_fac) in {'d<1/2': (0.0, 0.5), '[1/2,D]': (0.5, D)}.items():
                dhi = min(dhi_fac, L / N)
                dlo = dlo_fac if dlo_fac == 0.0 else min(dlo_fac, dhi)
                if dhi <= dlo + 1e-9:
                    continue
                best = (np.inf, None)
                for st in range(8):
                    th0 = rng.normal(0, 2, size=N - 1 if N > 2 else 1)
                    if N == 2:
                        th0 = np.array([rng.normal(0, 3)])
                    fun = lambda th: cost_param(th, N, L, max(dlo, 1e-9), dhi)[0]
                    res = minimize(fun, th0, method='Nelder-Mead',
                                   options=dict(maxiter=4000, xatol=1e-9, fatol=1e-12))
                    if res.fun < best[0]:
                        best = (res.fun, cost_param(res.x, N, L, max(dlo, 1e-9), dhi)[1])
                gaps = best[1]
                out.append((L, N, rng_name, best[0], gaps.min()))
                flag = "" if best[0] >= 2 / 3 else "   <-- BELOW 2/3"
                print(f"  L={L:5.2f} N={N:2d} range {rng_name:8s}: min cost {best[0]:.6f} "
                      f"(d*={gaps[0]:.5f}, max gap {gaps.max():.3f}){flag}", flush=True)
    return out


if __name__ == '__main__':
    part_a()
    part_b()
    part_c()
    print("\nNote: lemma claims cost >= 2/3 only for L >= 4; L = 2, 3 rows are out-of-scope probes.")

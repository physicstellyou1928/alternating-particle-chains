#!/usr/bin/env python3
"""Multi-start local minimisation of H_N/N over strictly ordered alternating cells at fixed density.

b = a h^2 (units a=1 => h = sqrt b), L = N h.  Gaps d = L * softmax(z) (all gaps > 0, sum = L).
Analytic gradient (image-sum energy).  Positive controls: b = 2.0 (collapse competitor of the
'insertion' family should beat uniform at N = 12), b = 1.0.
Uses a Pool of 2 worker processes (<= 2 cores).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, json
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from my_chain import H_img, H_img_grad_x, e_unif, H_gap

NSTART = int(os.environ.get("NSTART", "300"))


def obj(z, L):
    z = z - z.max()
    p = np.exp(z); p /= p.sum()
    d = L * p
    d = np.maximum(d, 1e-300)
    H, gx = H_img_grad_x(d)
    N = len(d)
    # x_i = sum_{j<i} d_j, i = 1..N-1 ; dH/dd_j = sum_{i=j+1}^{N-1} gx_i
    G = np.zeros(N)
    G[:N - 1] = np.cumsum(gx[1:][::-1])[::-1]
    gz = L * p * (G - np.dot(G, p))
    return H, gz


def starts(N, L, h, rng, n):
    out = []
    for t in range(n):
        typ = t % 6
        if typ == 0:
            w = rng.dirichlet(np.full(N, rng.choice([0.2, 0.5, 1.0, 3.0, 10.0])))
        elif typ == 1:
            w = np.full(N, 1.0) * np.exp(rng.normal(0, rng.choice([0.01, 0.1, 0.3]), N))
        elif typ == 2:  # collapsed dimers (insertion-type competitor)
            k = rng.integers(1, max(2, N // 2))
            w = np.full(N, 1.0)
            pos = rng.choice(N // 2, size=min(k, N // 2), replace=False) * 2 + rng.integers(0, 2)
            w[pos % N] = 10 ** rng.uniform(-4, -0.5, size=len(pos))
            w *= np.exp(rng.normal(0, 0.05, N))
        elif typ == 3:  # period-2 pattern of gaps (a,b,a,b,...)
            r = 10 ** rng.uniform(-2, 0)
            w = np.tile([r, 1.0], N // 2) * np.exp(rng.normal(0, 0.05, N))
        elif typ == 4:  # clusters of 4 sites
            w = np.full(N, 1.0)
            for i in range(N):
                if i % 4 != 3:
                    w[i] = 10 ** rng.uniform(-2, -0.3)
            w *= np.exp(rng.normal(0, 0.05, N))
            w = np.roll(w, rng.integers(0, N))
        else:  # one large void
            w = np.exp(rng.normal(0, 0.2, N))
            w[rng.integers(0, N)] *= rng.uniform(2, N)
        w = np.abs(w) / np.sum(np.abs(w))
        out.append(np.log(np.maximum(w, 1e-300)))
    return out


def run_case(args):
    b, N, seed = args
    rng = np.random.default_rng(seed)
    h = np.sqrt(b)
    L = N * h
    eu = e_unif(h)
    t0 = time.time()
    res_list = []
    if N == 2:
        # one degree of freedom: d in (0, L/2] (symmetric); dense scan + local refine
        ds = np.concatenate([np.logspace(-8, np.log10(L / 2), 4000), np.linspace(1e-6, L / 2, 20000)])
        Hs = np.array([H_img([x, L - x]) for x in ds])
        i = int(np.argmin(Hs))
        best_d = np.array([ds[i], L - ds[i]])
        best = Hs[i] / 2 - eu
        nonu = [(Hs[j] / 2 - eu, ds[j]) for j in range(len(ds)) if abs(ds[j] - L / 2) > 1e-2]
        best_nonuni = min(nonu)[0] if nonu else None
        return dict(b=b, N=N, h=h, e_unif=eu, best_excess=best, best_gaps=best_d.tolist(),
                    best_nonuniform_excess=best_nonuni, n_local_min=None, nstart=len(ds),
                    distinct_minima=[], time=time.time() - t0)
    minima = []
    for z0 in starts(N, L, h, rng, NSTART):
        r = minimize(obj, z0, args=(L,), jac=True, method='L-BFGS-B',
                     options=dict(maxiter=20000, gtol=1e-11, ftol=1e-15, maxcor=30))
        z = r.x - r.x.max(); p = np.exp(z); p /= p.sum(); d = L * p
        Hn = H_img(d) / N
        minima.append((Hn - eu, d))
    minima.sort(key=lambda t: t[0])
    best_excess, best_d = minima[0]
    # distinct local minima (by excess energy, rounded), with deviation from uniform
    distinct = {}
    for ex, d in minima:
        key = round(ex, 9)
        if key not in distinct:
            distinct[key] = (ex, float(np.max(np.abs(d - h))), float(d.min()))
    nonuni = [v for v in distinct.values() if v[1] > 1e-3]
    best_nonuni = min(nonuni)[0] if nonuni else None
    return dict(b=b, N=N, h=h, e_unif=eu, best_excess=best_excess, best_gaps=best_d.tolist(),
                best_nonuniform_excess=best_nonuni, n_local_min=len(distinct), nstart=NSTART,
                distinct_minima=sorted(distinct.values())[:8], time=time.time() - t0)


if __name__ == '__main__':
    bs = [float(x) for x in os.environ.get("BS", "4,4.2,5,3,3.5,2.0").split(",")]
    Ns = [int(x) for x in os.environ.get("NS", "2,4,6,8,10,12").split(",")]
    tasks = [(b, N, 1000 * int(10 * b) + N) for b in bs for N in Ns]
    t0 = time.time()
    with Pool(2) as pool:
        results = pool.map(run_case, tasks, chunksize=1)
    outp = os.environ.get("OUT", __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'stress_min.json'))
    with open(outp, "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    print(f"{'b':>5} {'N':>3} {'e(h)':>14} {'best H/N - e(h)':>16} {'best non-unif excess':>21} {'#minima':>8} {'max|d-h| of best':>17} {'t(s)':>6}")
    for r in results:
        dev = np.max(np.abs(np.array(r['best_gaps']) - r['h']))
        bn = r['best_nonuniform_excess']
        bn_s = f"{bn:21.3e}" if bn is not None else f"{'none':>21}"
        print(f"{r['b']:5.2f} {r['N']:3d} {r['e_unif']:14.10f} {r['best_excess']:16.3e} {bn_s} "
              f"{str(r['n_local_min']):>8} {dev:17.3e} {r['time']:6.1f}")
    print(f"total wall {time.time()-t0:.1f}s")

"""Search for INTERIOR (strictly ordered, all gaps > 0) local minima other than U, using an
unconstrained softmax parameterization d = N softmax(y) (never touches the boundary) and BFGS.
A candidate counts as an interior local minimum if min gap > 1e-3, projected gradient ~ 0 and
the tangent-space Hessian (finite differences of the analytic gradient) is positive definite.
usage: interior.py OUT.json"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from chain import Chain
from search import canonical, describe

outp = sys.argv[1]
rng = np.random.default_rng(99)


def softmax(y):
    e = np.exp(y - y.max())
    return e / e.sum()


def tangent_hessian(ch, d, h=1e-6):
    N = ch.N
    # orthonormal basis of {v: sum v = 0}
    Q, _ = np.linalg.qr(np.vstack([np.ones(N), np.eye(N)[:-1]]).T)
    B = Q[:, 1:]
    H = np.zeros((N - 1, N - 1))
    for k in range(N - 1):
        gp = ch.energy_grad(d + h * B[:, k])[1]
        gm = ch.energy_grad(d - h * B[:, k])[1]
        H[:, k] = B.T @ (gp - gm) / (2 * h)
    H = 0.5 * (H + H.T)
    return np.linalg.eigvalsh(H)


res = {}
for N in [4, 6, 8, 10, 12, 16]:
    for b in [0.25, 0.5, 0.8, 1.0, 1.08, 1.2, 1.5, 2.0, 2.3, 2.47, 2.6, 3.0, 4.0]:
        ch = Chain(N, b)
        EU = ch.uniform_energy()
        t0 = time.time()

        def fg(y):
            p = softmax(y)
            d = N * p
            E, g = ch.energy_grad(d)
            # chain rule: dd/dy = N (diag(p) - p p^T)
            gy = N * (p * g - p * (p @ g))
            return E, gy
        mins = {}
        for rep in range(150):
            a = [0.3, 1.0, 4.0, 20.0][rep % 4]
            y0 = np.log(rng.dirichlet(np.full(N, a)) + 1e-12)
            r = minimize(fg, y0, jac=True, method='BFGS', options={'gtol': 1e-11, 'maxiter': 3000})
            d = N * softmax(r.x)
            if d.min() < 1e-3:
                continue  # heading to the boundary (coincident pair) - not interior
            E, g = ch.energy_grad(d)
            pg = g - g.mean()  # gradient projected onto sum-zero tangent space
            if np.abs(pg).max() > 1e-7:
                continue
            ev = tangent_hessian(ch, d)
            k = canonical(d, 4)
            if k not in mins:
                mins[k] = {'delta': E - EU, 'min_gap': float(d.min()), 'hess_min_eig': float(ev.min()),
                           'is_U': bool(np.abs(d - 1).max() < 1e-4), 'gaps': [round(float(x), 5) for x in k]}
        lst = sorted(mins.values(), key=lambda r: r['delta'])
        locmins = [m for m in lst if m['hess_min_eig'] > 1e-9]
        res[f'{N}_{b}'] = {'N': N, 'b': b, 'interior_critical_points': lst[:10],
                           'interior_local_minima_nonU': [m for m in locmins if not m['is_U']][:10],
                           'U_is_local_min': any(m['is_U'] for m in locmins), 'time_s': time.time() - t0}
        nonU = res[f'{N}_{b}']['interior_local_minima_nonU']
        print(f"N={N} b={b}: interior crit pts={len(lst)}, U local min={res[f'{N}_{b}']['U_is_local_min']}, "
              f"non-U interior local minima={len(nonU)}" + (f" best delta={nonU[0]['delta']:+.3e} gaps={nonU[0]['gaps']}" if nonU else ''),
              flush=True)
        json.dump(res, open(outp, 'w'), indent=1)

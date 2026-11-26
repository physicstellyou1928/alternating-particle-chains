#!/usr/bin/env python3
"""Adversarial local optimisation: try to find alternating Riesz chains below the uniform chain.

Gap parametrisation g = N softmax(z) (mean gap 1, fixed density; Riesz energy is homogeneous so ell=1 is WLOG).
Objective J(z) = E_p(g)/E_p(U) - 1  (Theorem 3 says J >= 0 with equality only at uniform).
Methods: L-BFGS-B with analytic gradient (d zeta(p,a)/da = -p zeta(p+1,a)) and Nelder-Mead, many random starts.
Best attempts are re-evaluated with mpmath Hurwitz zeta (40 digits).
Controls:  (i) Gaussian f = exp(-r^2/4) (N=4,8): the optimiser MUST find J<0 (paper's counterexample regime);
          (ii) exponential kernels kappa = 0.3, 3: J >= 0 expected.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mpmath as mp
from scipy.optimize import minimize
from chainlib import _Zreg_np, riesz_energy_mp, gauss_energy_np

mp.mp.dps = 40
rng = np.random.default_rng(271828)
T0 = time.time()
NSTART = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def windows(N):
    G = np.arange(2 * N)
    return [[(i + l) % N for l in range(m)] for i in range(N) for m in range(1, N + 1)]


class Riesz:
    def __init__(self, N, p):
        self.N, self.p = N, p
        self.EU = 2 * float(mp.altzeta(p))   # ell = 1
        self.sg = np.where(np.arange(1, N + 1) % 2 == 1, 1.0, -1.0)
        idx = np.arange(N)[:, None] + np.arange(1, N + 1)[None, :]
        self.idx = idx
        # incidence: W[(i,m), k] = 1 if gap k in window starting at i of length m
        W = np.zeros((N, N, N))
        for i in range(N):
            for m in range(1, N + 1):
                for l in range(m):
                    W[i, m - 1, (i + l) % N] = 1.0
        self.W = W

    def gaps(self, z):
        e = np.exp(z - z.max())
        return self.N * e / e.sum()

    def energy_grad_g(self, g):
        N, p = self.N, self.p
        L = g.sum()
        cs = np.concatenate([[0.0], np.cumsum(np.concatenate([g, g]))])
        D = cs[self.idx] - cs[np.arange(N)][:, None]       # D[i, m-1] = x_{i+m} - x_i
        A = D / L
        Z = _Zreg_np(p, A)
        E = 2 * np.sum(Z * self.sg[None, :]) * L ** (-p) / N   # left sums = right sums after summing over i
        dZ = -p * (_Zreg_np(p + 1, A) + 1.0 / p)               # d zeta(p,a)/da = -p zeta(p+1,a); zeta = Zreg + 1/(s-1)
        coef = 2 * self.sg[None, :] * dZ * L ** (-p) / N / L     # dE/dD (L held fixed: softmax keeps sum)
        grad_g = np.einsum('im,imk->k', coef, self.W)
        return E, grad_g

    def J(self, z):
        g = self.gaps(z)
        E, gg = self.energy_grad_g(g)
        grad_z = g * (gg - np.dot(g, gg) / self.N)
        return E / self.EU - 1, grad_z / self.EU

    def Jonly(self, z):
        return self.J(z)[0]


def exp_energy_np(g, kappa):
    N = len(g); L = g.sum()
    cs = np.concatenate([[0.0], np.cumsum(np.concatenate([g, g]))])
    idx = np.arange(N)[:, None] + np.arange(1, N + 1)[None, :]
    D = cs[idx] - cs[np.arange(N)][:, None]
    sg = np.where(np.arange(1, N + 1) % 2 == 1, 1.0, -1.0)
    return 2 * np.sum(sg[None, :] * np.exp(-kappa * D)) / (-np.expm1(-kappa * L)) / N


def run_starts(fun, N, nstart, jac=None, nm_maxN=10):
    best = (np.inf, None, None)
    results = []
    for s in range(nstart):
        sigma = [0.05, 0.3, 1.0, 2.5][s % 4]
        z0 = sigma * rng.standard_normal(N)
        for method in (['L-BFGS-B', 'Nelder-Mead'] if N <= nm_maxN else ['L-BFGS-B']):
            try:
                if method == 'L-BFGS-B':
                    r = minimize(fun, z0, jac=jac, method='L-BFGS-B',
                                 options=dict(maxiter=3000, ftol=1e-16, gtol=1e-12))
                    val = r.fun if jac is None else r.fun
                else:
                    f0 = (lambda z: fun(z)[0]) if jac is True else fun
                    r = minimize(f0, z0, method='Nelder-Mead',
                                 options=dict(maxiter=4000 * N, maxfev=6000 * N, xatol=1e-12, fatol=1e-17, adaptive=True))
                    val = r.fun
            except FloatingPointError:
                continue
            results.append(val)
            if val < best[0]:
                best = (val, r.x.copy(), method)
    return best, results


np.seterr(over='ignore', under='ignore', invalid='ignore', divide='ignore')
summary = {}

# gradient check
Rt = Riesz(6, 0.3)
z = 0.7 * rng.standard_normal(6)
f0, g0 = Rt.J(z)
fd = np.array([(Rt.Jonly(z + 1e-6 * e) - Rt.Jonly(z - 1e-6 * e)) / 2e-6 for e in np.eye(6)])
print(f"gradient check (N=6,p=0.3): max|analytic-fd| = {np.max(np.abs(g0-fd)):.2e} (|grad| ~ {np.max(np.abs(g0)):.2e})")

print("\n=== Riesz: minimise J = E/E(U) - 1 ===")
for ps in ['0.1', '0.3', '0.5', '0.65', '1', '2', '6']:
    p = float(ps)
    for N in [2, 4, 6, 8, 10, 12, 16, 20]:
        R = Riesz(N, p)
        best, results = run_starts(R.J, N, NSTART, jac=True)
        Jb, zb, meth = best
        gb = R.gaps(zb)
        # mp re-evaluation of the best point
        gm = [mp.mpf(x) for x in gb]
        Em = riesz_energy_mp(gm, mp.mpf(ps))
        EUm = 2 * mp.altzeta(mp.mpf(ps)) * (mp.fsum(gm) / N) ** (-mp.mpf(ps))
        Jm = Em / EUm - 1
        dev = float(np.max(np.abs(gb - 1)))
        n_nonuni = int(np.sum(np.array(results) > 1e-8))
        summary[f"p={ps},N={N}"] = dict(J_float=float(Jb), J_mp=mp.nstr(Jm, 5), max_gap_dev=dev, method=meth,
                                       runs=len(results), runs_ending_J_gt_1em8=n_nonuni,
                                       worst_run_J=float(np.max(results)))
        print(f"p={ps:5s} N={N:2d}: best J_float={Jb: .3e}  J_mp={mp.nstr(Jm, 4):>11s}  max|g-1|={dev:.2e}  ({meth}); "
              f"runs={len(results)}, runs stopping with J>1e-8: {n_nonuni}  ({time.time()-T0:.0f}s)")
        sys.stdout.flush()

print("\n=== Control (ii): exponential kernels, J = E_kappa/E_kappa(U) - 1 (ell = 1) ===")
for kappa in [0.3, 3.0]:
    EU = 2 / (1 + np.exp(kappa))
    for N in [4, 8, 12]:
        R = Riesz(N, 1.0)
        fun = lambda z, R=R, kappa=kappa: exp_energy_np(R.gaps(z), kappa) / EU - 1
        best, results = run_starts(fun, N, max(4, NSTART // 2), jac=None)
        print(f"kappa={kappa} N={N:2d}: best J={best[0]: .3e}  max|g-1|={np.max(np.abs(R.gaps(best[1]) - 1)):.2e}")
        summary[f"exp kappa={kappa},N={N}"] = float(best[0])

print("\n=== Control (i): Gaussian f = exp(-r^2/4), ell = 1 (the optimiser should find J<0) ===")
for N in [4, 8]:
    R = Riesz(N, 1.0)
    EUg = gauss_energy_np(np.ones(N), 0.25)
    fun = lambda z, R=R, EUg=EUg: gauss_energy_np(R.gaps(z), 0.25) / EUg - 1
    best, results = run_starts(fun, N, max(4, NSTART // 2), jac=None)
    gb = R.gaps(best[1])
    x = np.concatenate([[0], np.cumsum(gb)[:-1]])
    print(f"Gaussian N={N}: E(U)={EUg:.12f}  best E={EUg*(1+best[0]):.12f}  J={best[0]: .4e}  positions={np.round(x, 4).tolist()}")
    summary[f"gauss N={N}"] = dict(EU=EUg, best=EUg * (1 + best[0]), positions=x.tolist())
print(f"\nPaper's X=(0,1.5,2,2.5): E = {gauss_energy_np(np.array([1.5, .5, .5, 1.5]), 0.25):.12f}; U: {gauss_energy_np(np.ones(4), 0.25):.12f}")

json.dump(summary, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's6_summary.json'), 'w'), indent=1, default=str)
print(f"time {time.time()-T0:.0f}s")

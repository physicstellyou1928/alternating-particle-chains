"""Global search machinery over gap vectors on the simplex {d_i >= 0, sum d = N}."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, math
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain import Chain


def project_simplex(v, z):
    """Euclidean projection onto {x >= 0, sum x = z} (Duchi et al.)."""
    n = len(v)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, n + 1) > (css - z))[0][-1]
    theta = (css[rho] - z) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def local_min(ch, d0, maxiter=2000):
    N = ch.N
    d0 = project_simplex(np.asarray(d0, float), N)
    cons = [{'type': 'eq', 'fun': lambda d: d.sum() - N, 'jac': lambda d: np.ones(N)}]
    try:
        r = minimize(ch.energy_grad, d0, jac=True, method='SLSQP', bounds=[(0.0, N)] * N,
                     constraints=cons, options={'ftol': 1e-16, 'maxiter': maxiter})
        d = project_simplex(np.clip(r.x, 0, None), N)
    except Exception:
        d = d0
    d = polish(ch, d)
    return ch.energy(d), d


def polish(ch, d, zero_tol=1e-9, rounds=2):
    """Fix (near-)zero gaps at exactly 0 and refine the rest with BFGS in a reduced
    parameterization (last free gap eliminated by the sum constraint).  Accept only if
    the result stays feasible and does not raise the energy."""
    N = ch.N
    best_d, best_E = d.copy(), ch.energy(d)
    for _ in range(rounds):
        cur = best_d.copy()
        free = np.nonzero(cur > zero_tol)[0]
        cur[cur <= zero_tol] = 0.0
        cur = cur * (N / cur.sum())
        if len(free) < 2:
            break
        F, last = free[:-1], free[-1]

        def build(y):
            dd = cur.copy(); dd[F] = y; dd[last] = N - y.sum()
            return dd

        def fg(y):
            dd = build(y)
            E, g = ch.energy_grad(dd)
            return E, g[F] - g[last]
        try:
            r = minimize(fg, cur[F], jac=True, method='BFGS', options={'gtol': 1e-14, 'maxiter': 400})
            dd = build(r.x)
        except Exception:
            break
        if dd.min() < 0:
            break
        E = ch.energy(dd)
        if E <= best_E:
            best_E, best_d = E, dd
        else:
            break
    return best_d


def canonical(d, ndig=6):
    """Representative of the gap sequence modulo cyclic shifts and reversal."""
    d = np.asarray(d)
    N = len(d)
    cands = []
    for seq in (d, d[::-1]):
        for k in range(N):
            cands.append(tuple(np.round(np.roll(seq, -k), ndig)))
    return min(cands)


def min_period(d, tol=1e-6):
    N = len(d)
    for p in range(2, N + 1, 2):
        if N % p == 0 and np.allclose(d, np.roll(d, -p), atol=tol):
            return p
    return N


def describe(d):
    d = np.asarray(d)
    c = np.array(canonical(d, 4))
    nz = int((d < 1e-6).sum())
    nsmall = int((d < 0.35).sum())
    return {'gaps': [round(float(x), 6) for x in c], 'min_gap': float(d.min()), 'n_zero_gaps': nz,
            'n_gaps_lt_0.35': nsmall, 'min_period': min_period(d)}


def structured_starts(N, rng):
    S = []
    one = np.ones(N)
    # insertion: M sites uniform + (N-M)/2 coincident (slightly opened) pairs
    for M in range(2, N, 2):
        P = (N - M) // 2
        t = N / M
        for place in range(3):
            g = []
            # put pairs in lattice gaps chosen evenly / clustered / random
            if place == 0:
                slots = set(np.round(np.linspace(0, M, P, endpoint=False)).astype(int) % M)
                slots = list(slots) + [s for s in range(M) if s not in slots][:P - len(slots)]
            elif place == 1:
                slots = list(range(P)) if P <= M else list(range(M))
            else:
                slots = list(rng.choice(M, size=min(P, M), replace=False))
            cnt = np.zeros(M, int)
            for k in range(P):
                cnt[slots[k % len(slots)]] += 1
            for j in range(M):
                c = cnt[j]
                eps = 1e-3
                gs = (t - c * eps) / (c + 1)
                for q in range(c):
                    g += [gs, eps]
                g.append(gs)
            g = np.array(g)
            if len(g) == N:
                S.append(g * N / g.sum())
    # dimerization and period-4 modulations
    for u in [0.2, 0.5, 0.8, 0.95]:
        S.append(one + u * np.array([(-1) ** i for i in range(N)]))
        if N % 4 == 0:
            S.append(one + u * np.array([[1, 0, -1, 0][i % 4] for i in range(N)]))
            S.append(one + u * np.array([[1, -1, -1, 1][i % 4] for i in range(N)]))
    # T1-like cluster patterns (big, small, small, big) repeated
    for sm in [0.2, 0.5, 0.8]:
        if N % 4 == 0:
            S.append(np.array([[2 - sm, sm, sm, 2 - sm][i % 4] for i in range(N)]))
    # single long-wave modulation
    for amp in [0.3, 0.7]:
        S.append(one + amp * np.cos(2 * np.pi * np.arange(N) / N))
    return [project_simplex(s, N) for s in S]


def random_starts(N, n, rng):
    S = []
    alphas = [0.15, 0.4, 1.0, 3.0, 10.0]
    for i in range(n):
        a = alphas[i % len(alphas)]
        S.append(rng.dirichlet(np.full(N, a)) * N)
    return S


def global_search(N, b, rng, nrand=200, nhop=60, extra_starts=(), keep=8):
    ch = Chain(N, b)
    EU = ch.uniform_energy()
    pool = {}

    def add(E, d):
        key = canonical(d, 5)
        if key not in pool or E < pool[key][0]:
            pool[key] = (E, d)

    starts = list(extra_starts) + structured_starts(N, rng) + random_starts(N, nrand, rng)
    for s in starts:
        E, d = local_min(ch, s)
        add(E, d)
    # basin hopping from the best few distinct minima
    for it in range(nhop):
        items = sorted(pool.values(), key=lambda t: t[0])[:keep]
        E0, d0 = items[it % len(items)]
        scale = [0.05, 0.15, 0.4][it % 3]
        trial = d0 + scale * rng.standard_normal(N)
        # occasionally swap/merge structure: collapse a random gap or open a zero gap
        if it % 5 == 4:
            j = rng.integers(N); trial = d0.copy(); trial[j] = 0.0 if d0[j] > 1e-3 else 0.5
        E, d = local_min(ch, trial)
        add(E, d)
    items = sorted(pool.values(), key=lambda t: t[0])
    return ch, EU, items

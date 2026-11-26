"""Critic check 1b (fixed: feasibility enforced) (floating point, numpy/scipy, 1 thread).
(a) Cross-check the float minima reported by lit_bkn / audit_riesz (a=1/4, rho=1, N=4..12)
    against the coincident-pair insertion family  E_M = 1 - (M/N) V(sqrt(b) N/M)  (landscape's claim
    that every minimizer that beats U has this form).
(b) Multistart check of en/gaussian-infimum.md Theorem 1 (infimum = antipodal dipole for q<=1/3)
    for N=4,6,8 at several s = alpha L^2, and one point outside (s=12, 22).
(c) Theorem 3 of en/gaussian-infimum.md: N=4, L=4, alpha=1/4, constrained min with gaps >= h,
    coefficient (M_N(h)-I_N)/h^2 vs 0.37088222.
Energy: E = 1 - Q/N,  Q = (sqrt(pi/alpha)/L) sum_m q^{m^2} |S_m|^2, q = exp(-pi^2/(alpha L^2)),
S_m = sum_j (-1)^j exp(2 pi i m x_j / L).  Independently written from the definition.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize

def energy_factory(N, L, alpha, M=60):
    q = np.exp(-np.pi**2/(alpha*L*L))
    ms = np.arange(-M, M+1)
    w = q**(ms.astype(float)**2)
    c = np.sqrt(np.pi/alpha)/L
    sig = (-1.0)**np.arange(N)
    def E_of_x(x):
        ph = np.exp(2j*np.pi*np.outer(ms, x)/L)
        S = ph @ sig
        return 1 - c*np.sum(w*np.abs(S)**2)/N
    def E_of_gaps(d):  # d = first N-1 gaps; last gap = L - sum(d)
        x = np.concatenate([[0.0], np.cumsum(d)])
        return E_of_x(x)
    return E_of_x, E_of_gaps

def V(s, M=400):
    m = np.arange(-M, M+1)
    return np.sum((-1.0)**m*np.exp(-(s*m)**2))

def multistart(N, L, alpha, nstart=150, hmin=0.0, seed=1):
    _, Eg = energy_factory(N, L, alpha)
    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    cons = [{"type": "ineq", "fun": lambda d: L - hmin - np.sum(d)}]
    bnds = [(hmin, L)]*(N-1)
    starts = [rng.dirichlet(np.ones(N)*a)*(L-N*hmin)+hmin for a in (0.3, 1, 3) for _ in range(nstart//3)]
    starts.append(np.full(N, L/N))
    for d0 in starts:
        r = minimize(Eg, d0[:-1], method="SLSQP", bounds=bnds, constraints=cons,
                     options={"ftol": 1e-15, "maxiter": 500})
        dfull = np.append(r.x, L - np.sum(r.x))
        if dfull.min() < hmin - 1e-9:   # infeasible endpoint: discard
            continue
        if r.fun < best[0]:
            best = (r.fun, dfull)
    return best

print("=== (a) a=1/4, rho=1: insertion family vs reported float minima ===")
b = 0.25
reported = {4: 0.84969, 6: 0.73685, 8: 0.75916, 10: 0.76615, 12: 0.73685}
for N in (4, 6, 8, 10, 12):
    EU = 1 - V(np.sqrt(b))
    cands = [(1 - (M/N)*V(np.sqrt(b)*N/M), M) for M in range(2, N+1, 2)]
    Emin, Mbest = min(cands)
    ms_best = multistart(N, N, b, nstart=90)[0]
    print(f"N={N:2d}  E(U)={EU:.10f}  best insertion E={Emin:.6f} (M={Mbest})  "
          f"multistart={ms_best:.6f}  reported={reported[N]}")

print("\n=== (b) gaussian-infimum Thm 1: min over closed simplex vs dipole I_N (q<=1/3 iff s<=8.984) ===")
for N in (4, 6, 8):
    L = float(N)
    for s in (2.0, 5.0, 8.9, 12.0, 22.0):
        alpha = s/L**2
        Ex, Eg = energy_factory(N, L, alpha)
        I_N = Ex(np.array([0.0, L/2] + [L/2]*(N-2)))  # + at 0, - at L/2, (N-2)/2 neutral pairs at L/2
        q = np.exp(-np.pi**2/s)
        best, dbest = multistart(N, L, alpha, nstart=150)
        print(f"N={N} s={s:5.1f} q={q:.4f}  I_N(dipole)={I_N:.12f}  multistart min={best:.12f}  "
              f"diff={best-I_N:+.2e}  gaps={np.round(np.sort(dbest),4)}")

print("\n=== (c) gaussian-infimum Thm 3, N=4, L=4, alpha=1/4: coefficient (M(h)-I)/h^2 ===")
N, L, alpha = 4, 4.0, 0.25
Ex, Eg = energy_factory(N, L, alpha)
I4 = Ex(np.array([0.0, 2.0, 2.0, 2.0]))
print(f"I_4 = {I4:.15f} (note claims 0.849687099565508)")
for h in (0.04, 0.02, 0.01):
    best, d = multistart(N, L, alpha, nstart=150, hmin=h, seed=7)
    print(f"h={h}: M(h)={best:.15f}  (M-I)/h^2={(best-I4)/h**2:.8f}  gaps={np.round(d,5)}")
print("claimed coefficient 0.37088222")

"""Debug the N=8, s=8.9 multistart result of c1 (apparent value below the dipole I_N).
Recompute the best configuration with (i) Fourier energy, (ii) independent real-space image sum,
check constraint residuals and ordering, and identify cluster net charges."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize
import mpmath as mp

N, L, s = 8, 8.0, 8.9
alpha = s/L**2
q = np.exp(-np.pi**2/s)
ms = np.arange(-60, 61); w = q**(ms.astype(float)**2); c = np.sqrt(np.pi/alpha)/L
sig = (-1.0)**np.arange(N)
def Ex(x):
    S = np.exp(2j*np.pi*np.outer(ms, x)/L) @ sig
    return 1 - c*np.sum(w*np.abs(S)**2)/N
def Eg(d):
    return Ex(np.concatenate([[0.0], np.cumsum(d)[:-1]]))
def Ereal(x, K=6):
    mp.mp.dps = 30
    tot = mp.mpf(0)
    for i in range(N):
        for j in range(N):
            for k in range(-K, K+1):
                if i == j and k == 0: continue
                r = mp.mpf(x[j]) + k*L - mp.mpf(x[i])
                tot += -sig[i]*sig[j]*mp.e**(-alpha*r*r)
    return tot/N

rng = np.random.default_rng(1)
cons = [{"type": "eq", "fun": lambda d: np.sum(d)-L}]
best = (np.inf, None)
for a in (0.3, 1, 3):
    for _ in range(50):
        d0 = rng.dirichlet(np.ones(N)*a)*L
        r = minimize(Eg, d0, method="SLSQP", bounds=[(0, L)]*N, constraints=cons,
                     options={"ftol": 1e-15, "maxiter": 500})
        if r.fun < best[0]: best = (r.fun, r.x)
E, d = best
print("best Fourier E =", E)
print("gaps (in order) =", d)
print("min gap =", d.min(), " sum-L =", d.sum()-L)
x = np.concatenate([[0.0], np.cumsum(d)[:-1]])
print("positions =", x, " x_last + d_last - L =", x[-1]+d[-1]-L)
print("real-space E (mpmath, K=6) =", Ereal(x))
I_N = 1 - (2/N)*(sum(np.exp(-alpha*(k*L)**2) for k in range(-20, 21))
                  - sum(np.exp(-alpha*(L/2+k*L)**2) for k in range(-20, 21)))
print("dipole I_N =", I_N)
# clusters: group positions within 1e-6
order = np.argsort(x)
clusters = []
for idx in order:
    if clusters and abs(x[idx]-clusters[-1][0]) < 1e-6:
        clusters[-1][1].append(idx)
    else:
        clusters.append([x[idx], [idx]])
for pos, ids in clusters:
    print(f"  cluster at {pos:.6f}: indices {ids}, net charge {int(sum(sig[i] for i in ids))}")
# project to closed simplex exactly (clip and renormalize) and re-evaluate
dc = np.clip(d, 0, None); dc *= L/dc.sum()
print("after clipping to simplex: E =", Eg(dc))

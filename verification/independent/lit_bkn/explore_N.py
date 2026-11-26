#!/usr/bin/env python3
"""FLOATING-POINT exploration (not a certificate): for f(r)=exp(-a r^2) at rho=1,
minimise BKN's E_F, F=(-f,-f,f), over A_N^1 for small even N (incl. N = 2 mod 4)
by multistart local optimisation over the gaps (softmax parametrisation keeps
gaps > 0 and sum = N). Reports min found vs E(e^1)."""
import numpy as np
from scipy.optimize import minimize

def energy(x, L, a, M=12):
    N = len(x)
    s = (-1.0) ** np.arange(N)
    d = x[None, :] - x[:, None]                     # x_j - x_i
    m = np.arange(-M, M + 1)
    D = d[:, :, None] + L * m[None, None, :]
    P = np.exp(-a * D * D).sum(axis=2)              # periodised kernel (includes self)
    return 1.0 - (s[:, None] * s[None, :] * P).sum() / N   # f(0)=1 self-term removed

def from_theta(th, N):
    w = np.exp(th - th.max()); g = N * w / w.sum()
    return np.concatenate([[0.0], np.cumsum(g)[:-1]])

rng = np.random.default_rng(1)
for a in (0.25, 0.5, 1.0):
    print(f"a = {a}:  (b = a*h^2 with h=1)")
    for N in (2, 4, 6, 8, 10, 12):
        EU = energy(np.arange(N, dtype=float), N, a)
        best, bx = EU, np.arange(N, dtype=float)
        for t in range(30):
            th0 = rng.normal(scale=1.0, size=N)
            r = minimize(lambda th: energy(from_theta(th, N), N, a), th0, method="BFGS",
                         options={"gtol": 1e-10, "maxiter": 2000})
            if r.fun < best - 1e-12:
                best, bx = r.fun, from_theta(r.x, N)
        gaps = np.diff(np.concatenate([bx, [N]]))
        print(f"  N={N:2d}: E(e)={EU:.12f}  min found={best:.12f}  diff={EU-best:.3e}  "
              f"min gap={gaps.min():.3e}")

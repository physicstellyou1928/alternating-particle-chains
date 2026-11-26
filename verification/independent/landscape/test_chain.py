import sys, time, math
import numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from chain import Chain, uniform_energy_formula
import mpmath as mp

# T1: N=L=4, f=exp(-r^2/4) -> b=1/4
c = Chain(4, 0.25)
print('K images', c.K)
print('E(U)', repr(c.uniform_energy()), 'formula', repr(uniform_energy_formula(0.25)))
print('E(X)', repr(c.energy(np.array([1.5, 0.5, 0.5, 1.5]))))

# brute force direct definition with mpmath (pair sum over j in Z, truncated wide)
def brute(x, N, b, J=60):
    mp.mp.dps = 30
    L = N
    tot = mp.mpf(0)
    for i in range(N):
        for jj in range(-J * N, J * N + N):
            if jj == i:
                continue
            xj = x[jj % N] + (jj // N) * L
            si = (-1) ** i; sj = (-1) ** (jj % N)
            tot += si * sj * mp.e ** (-b * (mp.mpf(x[i]) - xj) ** 2)
    return -tot / N
print('brute E(X)', brute([0, 1.5, 2, 2.5], 4, mp.mpf(1) / 4, J=10))
print('brute E(U)', brute([0, 1, 2, 3], 4, mp.mpf(1) / 4, J=10))

# gradient check
rng = np.random.default_rng(1)
for N, b in [(6, 0.3), (10, 1.5), (16, 4.0)]:
    c = Chain(N, b)
    d = rng.dirichlet(np.ones(N)) * N
    E, g = c.energy_grad(d)
    # directional derivative along v with sum v = 0
    v = rng.standard_normal(N); v -= v.mean()
    h = 1e-6
    fd = (c.energy(d + h * v) - c.energy(d - h * v)) / (2 * h)
    print(N, b, 'grad check', g @ v, fd, 'unif', c.uniform_energy(), uniform_energy_formula(b))
    t0 = time.time()
    for _ in range(2000):
        c.energy_grad(d)
    print('  time per eval (us)', (time.time() - t0) / 2000 * 1e6)

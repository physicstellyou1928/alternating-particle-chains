"""Independent energy code for the alternating periodic Gaussian chain.

Model (density 1): N even, L = N, signs s_i = (-1)^i, f(r) = exp(-b r^2),
  E(X) = -(1/N) sum_{i=0}^{N-1} sum_{j in Z, j != i} s_i s_j f(|x_i - x_j|)
       = f(0) - (1/N) sum_{i,j=0}^{N-1} s_i s_j K_L(x_i - x_j),
  K_L(z) = sum_{k in Z} f(z + k L).
Configurations are given by gaps d_0..d_{N-1} >= 0 with sum N; x_0 = 0,
x_i = d_0 + ... + d_{i-1}.

Image truncation: for |z| < L we keep |k| <= K.  Dropped terms have
|z + kL| >= K L, so the error per ordered pair is at most
 2 sum_{n>=K} exp(-b L^2 n^2) <= 2 exp(-b L^2 K^2) / (1 - exp(-b L^2 (2K+1))).
K is chosen so that this is < 1e-22 (far below double precision).
"""
import math
import numpy as np


def n_images(b, L, tol=1e-22):
    K = 1
    while True:
        bl = b * L * L
        tail = 2 * math.exp(-bl * K * K) / (1 - math.exp(-bl * (2 * K + 1)))
        if tail < tol:
            return K
        K += 1


class Chain:
    def __init__(self, N, b):
        assert N % 2 == 0
        self.N, self.b, self.L = N, b, float(N)
        self.K = n_images(b, self.L)
        self.k = np.arange(-self.K, self.K + 1) * self.L
        self.s = np.array([(-1) ** i for i in range(N)], dtype=float)
        self.ss = np.outer(self.s, self.s)

    def positions(self, d):
        x = np.empty(self.N)
        x[0] = 0.0
        np.cumsum(d[:-1], out=x[1:])
        return x

    def energy_x(self, x):
        z = (x[:, None] - x[None, :])[:, :, None] + self.k[None, None, :]
        Kz = np.exp(-self.b * z * z).sum(axis=2)
        return 1.0 - (self.ss * Kz).sum() / self.N

    def energy(self, d):
        return self.energy_x(self.positions(np.asarray(d, float)))

    def energy_grad(self, d):
        """E and dE/dd (L held fixed = N; d_{N-1} only enters via L, so its
        partial derivative is 0; use together with the constraint sum d = N)."""
        d = np.asarray(d, float)
        x = self.positions(d)
        z = (x[:, None] - x[None, :])[:, :, None] + self.k[None, None, :]
        ez = np.exp(-self.b * z * z)
        Kz = ez.sum(axis=2)
        E = 1.0 - (self.ss * Kz).sum() / self.N
        # dE/dx_i = -(2/N) s_i sum_j s_j K'(x_i - x_j),  K'(z) = sum -2 b z e
        Kp = (-2.0 * self.b * z * ez).sum(axis=2)
        gx = -(2.0 / self.N) * (self.ss * Kp).sum(axis=1)
        # x_i = sum_{l<i} d_l  -> dE/dd_l = sum_{i>l} gx_i
        gd = np.zeros(self.N)
        c = np.cumsum(gx[::-1])[::-1]  # c[i] = sum_{i'>=i} gx
        gd[:-1] = c[1:]
        return E, gd

    def uniform_energy(self):
        return self.energy(np.ones(self.N))


def V_series(s, mmax=None):
    """V(s) = sum_{m in Z} (-1)^m exp(-s^2 m^2) (float)."""
    if mmax is None:
        mmax = int(math.ceil(7.0 / max(s, 1e-3))) + 5
    m = np.arange(1, mmax + 1)
    return 1.0 + 2.0 * np.sum((-1.0) ** m * np.exp(-(s * m) ** 2))


def uniform_energy_formula(b):
    """E(U) at density 1: 1 - V(sqrt b) (infinite-lattice sum; equals finite cell)."""
    if b < 0.5:
        # Poisson dual: V(s) = sqrt(pi)/s sum_j exp(-pi^2 (j+1/2)^2 / s^2)
        s = math.sqrt(b)
        j = np.arange(0, 10)
        return 1.0 - 2.0 * math.sqrt(math.pi) / s * np.sum(np.exp(-(math.pi * (j + 0.5) / s) ** 2))
    return 1.0 - V_series(math.sqrt(b))

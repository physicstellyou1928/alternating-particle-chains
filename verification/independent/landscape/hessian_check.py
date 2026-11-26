"""Check Fourier Hessian eigenvalues at U against finite differences of the analytic gradient.
Predicted (gap variables, Euclidean norm, tangent space sum v = 0):
  lambda(k) = (4b/N) Lambda_b(k) / (1 - cos k),  k = 2 pi l / N, l = 1..N-1
  Lambda_b(k) = sum_m (-1)^{m+1} (2 b m^2 - 1) e^{-b m^2} (1 - cos m k)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from chain import Chain


def Lam(b, k):
    m = np.arange(1, 60)
    return np.sum((-1.0) ** (m + 1) * (2 * b * m * m - 1) * np.exp(-b * m * m) * (1 - np.cos(m * k)))


for N, b in [(4, 0.9), (4, 0.91), (8, 1.0), (16, 1.07), (16, 1.08), (24, 1.5), (48, 1.0815), (48, 1.08)]:
    ch = Chain(N, b)
    d = np.ones(N)
    Q, _ = np.linalg.qr(np.vstack([np.ones(N), np.eye(N)[:-1]]).T)
    B = Q[:, 1:]
    h = 1e-5
    H = np.zeros((N - 1, N - 1))
    for k in range(N - 1):
        gp = ch.energy_grad(d + h * B[:, k])[1]; gm = ch.energy_grad(d - h * B[:, k])[1]
        H[:, k] = B.T @ (gp - gm) / (2 * h)
    ev = np.sort(np.linalg.eigvalsh(0.5 * (H + H.T)))
    pred = np.sort([4 * b / N * Lam(b, 2 * math.pi * l / N) / (1 - math.cos(2 * math.pi * l / N)) for l in range(1, N)])
    print(f'N={N} b={b}: min eig FD {ev[0]:+.6e} predicted {pred[0]:+.6e}; max |FD-pred| over spectrum {np.abs(ev-pred).max():.2e}')

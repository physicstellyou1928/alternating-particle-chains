"""Own implementation (independent of the repo) of the alternating periodic Gaussian chain.

Units a = 1, f(r) = exp(-r^2).  A cell is given by its N gaps d_0..d_{N-1} (N even, all > 0),
sites x_0 = 0, x_i = d_0 + ... + d_{i-1}, period L = sum(d), signs sigma_i = (-1)^i.

  H_N = sum_{i in cell} sum_{j in Z, j != i} (-sigma_i sigma_j) f(|x_i - x_j|)        (doubly counted)
      = 2 sum_i sum_{m>=1} (-1)^{m+1} f(S_{i,m})                                    (gap series)
      = N - sum_{i,j in cell} sigma_i sigma_j K_L(x_i - x_j),  K_L(z) = sum_k f(z + kL)  (images)
"""
import numpy as np

RCUT = 9.0  # f(9) = e^{-81} ~ 6.6e-36


def f(r):
    return np.exp(-r * r)


def f1(r):
    return -2.0 * r * np.exp(-r * r)


def f2(r):
    return (4.0 * r * r - 2.0) * np.exp(-r * r)


def e_unif(h, mmax=None):
    """energy per particle of the equally spaced chain: e(h) = 2 sum (-1)^{m+1} f(mh)"""
    if mmax is None:
        mmax = int(np.ceil(RCUT / h)) + 2
    m = np.arange(1, mmax + 1)
    return 2.0 * np.sum((-1.0) ** (m + 1) * f(m * h))


def e_unif_d1(h, mmax=None):
    if mmax is None:
        mmax = int(np.ceil(RCUT / h)) + 2
    m = np.arange(1, mmax + 1)
    return 2.0 * np.sum((-1.0) ** (m + 1) * m * f1(m * h))


def mu(h):
    return e_unif(h) - h * e_unif_d1(h)


def windows(d):
    """return S[i, m-1] = S_{i,m} for m = 1..mmax, enough windows so that S > RCUT"""
    d = np.asarray(d, dtype=float)
    N = len(d)
    L = d.sum()
    reps = int(np.ceil(RCUT / L)) + 2
    mmax = N * reps
    ext = np.tile(d, reps + 1)
    cs = np.concatenate([[0.0], np.cumsum(ext)])
    idx = np.arange(N)[:, None]
    m = np.arange(1, mmax + 1)[None, :]
    S = cs[idx + m] - cs[idx]
    return S, mmax


def H_gap(d):
    S, mmax = windows(d)
    sgn = (-1.0) ** (np.arange(1, mmax + 1) + 1)
    return 2.0 * np.sum(sgn[None, :] * f(S))


def H_img(d):
    d = np.asarray(d, dtype=float)
    N = len(d)
    L = d.sum()
    x = np.concatenate([[0.0], np.cumsum(d)[:-1]])
    sig = (-1.0) ** np.arange(N)
    K = int(np.ceil(RCUT / L)) + 1
    k = np.arange(-K, K + 1)
    z = x[:, None] - x[None, :]
    KL = f(z[:, :, None] + k[None, None, :] * L).sum(axis=2)
    return N - np.sum(sig[:, None] * sig[None, :] * KL)


def H_img_grad_x(d):
    """H (images) and dH/dx_i for i=0..N-1 at fixed L"""
    d = np.asarray(d, dtype=float)
    N = len(d)
    L = d.sum()
    x = np.concatenate([[0.0], np.cumsum(d)[:-1]])
    sig = (-1.0) ** np.arange(N)
    K = int(np.ceil(RCUT / L)) + 1
    k = np.arange(-K, K + 1)
    z = x[:, None] - x[None, :]
    arg = z[:, :, None] + k[None, None, :] * L
    KL = f(arg).sum(axis=2)
    KLp = f1(arg).sum(axis=2)
    ss = sig[:, None] * sig[None, :]
    H = N - np.sum(ss * KL)
    gx = -2.0 * np.sum(ss * KLp, axis=1)
    return H, gx


def hessian_half(d):
    """(1/2) Hessian of H_M w.r.t. gap variables (period varying with gaps):
    sum_i sum_m (-1)^{m+1} f''(S_{i,m}) c c^T, c_j = multiplicity of gap j in window (i,m)."""
    d = np.asarray(d, dtype=float)
    N = len(d)
    S, mmax = windows(d)
    Hh = np.zeros((N, N))
    for i in range(N):
        c = np.zeros(N)
        for m in range(1, mmax + 1):
            c[(i + m - 1) % N] += 1.0
            if S[i, m - 1] > RCUT and m > 1:
                break
            w = (-1.0) ** (m + 1) * f2(S[i, m - 1])
            Hh += w * np.outer(c, c)
    return Hh


def delete_pair(d, k):
    """delete the two endpoints of gap k (sites k, k+1); return the remaining gap list (same L)"""
    d = list(d)
    N = len(d)
    if N == 2:
        return []
    merged = d[(k - 1) % N] + d[k] + d[(k + 1) % N]
    rest = [d[(k + 2 + t) % N] for t in range(N - 3)]
    return rest + [merged]


def H_any(d):
    return 0.0 if len(d) == 0 else H_img(d)

"""Independent library for the alternating periodic chain (audit_riesz).

Energy (paper eq. (1), BKN Def. 2.1):
   E_f(X) = -(1/N) sum_{i=0}^{N-1} sum_{j in Z, j != i} s_i s_j f(|x_i - x_j|),  s_i = (-1)^i,  x_{i+N} = x_i + L.
For j = i+k (k>=1) the summand is (-1)^(k+1) f(x_{i+k}-x_i); same to the left.
"""
import math
import numpy as np
import mpmath as mp

# ----------------------------------------------------------------------------------------------
# random cells
# ----------------------------------------------------------------------------------------------
MODES = ['dirichlet', 'near_uniform', 'tiny_gap', 'clustered_pairs', 'clustered_pairs_odd',
         'one_big_gap', 'period_doubling', 'lognormal', 'two_scale']


def random_gaps(rng, N, mode=None):
    """Return a numpy array of N strictly positive gaps with mean 1 (scale later)."""
    if mode is None:
        mode = MODES[rng.integers(len(MODES))]
    if mode == 'dirichlet':
        alpha = [0.05, 0.2, 0.5, 1.0, 3.0, 20.0, 200.0][rng.integers(7)]
        g = rng.dirichlet(np.full(N, alpha))
        g = np.maximum(g, 1e-14)
    elif mode == 'near_uniform':
        eps = 10.0 ** rng.uniform(-7, -0.5)
        g = 1 + eps * rng.uniform(-1, 1, N)
    elif mode == 'tiny_gap':
        g = rng.uniform(0.2, 2.0, N)
        nt = rng.integers(1, max(2, N // 2) + 1)
        idx = rng.choice(N, size=nt, replace=False)
        g[idx] = 10.0 ** rng.uniform(-12, -3, nt)
    elif mode == 'clustered_pairs':      # (x_{2k}, x_{2k+1}) close together (unlike species pairs)
        delta = 10.0 ** rng.uniform(-10, -0.05)
        g = np.empty(N); g[0::2] = delta; g[1::2] = 2 - delta
        g *= 1 + 1e-3 * rng.uniform(-1, 1, N) * rng.integers(0, 2)
    elif mode == 'clustered_pairs_odd':  # (x_{2k+1}, x_{2k+2}) close together
        delta = 10.0 ** rng.uniform(-10, -0.05)
        g = np.empty(N); g[1::2] = delta; g[0::2] = 2 - delta
    elif mode == 'one_big_gap':
        eps = 10.0 ** rng.uniform(-10, -1)
        g = np.full(N, eps) * rng.uniform(0.5, 1.5, N)
        g[rng.integers(N)] = N
    elif mode == 'period_doubling':
        eps = 10.0 ** rng.uniform(-6, -0.01)
        g = np.empty(N); g[0::2] = 1 + eps; g[1::2] = 1 - eps
        if N == 2 or rng.integers(2):
            pass
        else:  # period-4 modulation
            g = 1 + eps * np.cos(np.pi * np.arange(N) / 2 + rng.uniform(0, 2 * np.pi))
    elif mode == 'lognormal':
        sig = rng.uniform(0.1, 6.0)
        g = np.exp(sig * rng.standard_normal(N))
    elif mode == 'two_scale':
        g = np.where(rng.random(N) < 0.5, 10.0 ** rng.uniform(-8, -2), 1.0) * rng.uniform(0.5, 1.5, N)
    else:
        raise ValueError(mode)
    g = np.asarray(g, dtype=float)
    assert np.all(g > 0)
    return g / g.mean(), mode


# ----------------------------------------------------------------------------------------------
# exponential kernel f(r) = exp(-kappa r): closed periodized form (mpmath)
# ----------------------------------------------------------------------------------------------
def exp_energy_mp(gaps, kappa):
    """gaps: list of mpf (strictly positive). Returns (E, Q, L).  E = 1 - Q/N with
    Q = sum_{i,j in cell} s_i s_j K(x_i-x_j),  K(tau) = (e^{-k tau} + e^{-k(L-tau)})/(1-e^{-kL}), 0<=tau<L."""
    N = len(gaps)
    x = [mp.mpf(0)]
    for gg in gaps[:-1]:
        x.append(x[-1] + gg)
    L = x[-1] + gaps[-1]
    kap = mp.mpf(kappa)
    den = -mp.expm1(-kap * L)
    eL = mp.exp(-kap * L)
    em = [mp.exp(-kap * xi) for xi in x]   # e^{-k x_i}
    ep = [mp.exp(kap * xi) for xi in x]    # e^{+k x_i}
    Q = mp.mpf(0)
    for i in range(N):
        for j in range(i + 1):
            # tau = x_i - x_j in [0, L)
            Kij = (em[i] * ep[j] + eL * ep[i] * em[j]) / den
            sgn = 1 if (i + j) % 2 == 0 else -1
            Q += (sgn if i == j else 2 * sgn) * Kij
    return 1 - Q / N, Q, L


def exp_p_values_mp(gaps, kappa):
    """p_i = 1 + 2 sum_{m>=1} (-1)^m exp(-k (x_{i+m}-x_i))   (closed periodic geometric form)."""
    N = len(gaps)
    kap = mp.mpf(kappa)
    L = mp.fsum(gaps)
    den = -mp.expm1(-kap * L)
    ps = []
    for i in range(N):
        s = mp.mpf(0); dist = mp.mpf(0)
        for m in range(1, N + 1):
            dist += gaps[(i + m - 1) % N]
            s += (-1) ** m * mp.exp(-kap * dist)
        ps.append(1 + 2 * s / den)
    return ps


def exp_energy_brute_np(gaps, kappa, tol=1e-18, Mmax=400000):
    """Literal definition with truncated image sums (float64); sums j over |x_j - x_i| <= R."""
    gaps = np.asarray(gaps, float)
    N = len(gaps)
    L = gaps.sum()
    x = np.concatenate([[0.0], np.cumsum(gaps)[:-1]])
    R = -math.log(tol) / kappa
    nper = int(math.ceil(R / L)) + 1
    if nper * N > Mmax:
        nper = Mmax // N
    tot = 0.0
    js = np.arange(-nper * N, (nper + 1) * N)
    xj = x[js % N] + (js // N) * L
    sj = np.where(js % 2 == 0, 1.0, -1.0)
    for i in range(N):
        mask = js != i
        r = np.abs(xj[mask] - x[i])
        si = 1.0 if i % 2 == 0 else -1.0
        tot += -np.sum(si * sj[mask] * np.exp(-kappa * r))
    return tot / N


# ----------------------------------------------------------------------------------------------
# Riesz f(r) = r^{-p}
# ----------------------------------------------------------------------------------------------
def _Zreg_mp(p, a):
    """Regularised Hurwitz zeta: zeta(p,a) - 1/(p-1) (p != 1);  -digamma(a) at p = 1.
    The constant drops out of every alternating combination (sum of signs = 0 since N is even)."""
    if p == 1:
        return -mp.digamma(a)
    return mp.zeta(p, a) - 1 / (p - 1)


def riesz_energy_mp(gaps, p):
    """E = (1/N) sum_i [R_i + L_i],  R_i = sum_{k>=1} (-1)^{k+1} (x_{i+k}-x_i)^{-p} summed in order of
    increasing distance.  Grouping k = m + nN (m=1..N, n>=0) gives the absolutely convergent block series
    L^{-p} sum_m (-1)^{m+1} sum_n (a_m+n)^{-p} = L^{-p} sum_m (-1)^{m+1} zeta(p, a_m), a_m=(x_{i+m}-x_i)/L,
    valid for all p>0 by analytic continuation (sum_m (-1)^{m+1} = 0 kills the pole and the growth)."""
    p = mp.mpf(p)
    N = len(gaps)
    L = mp.fsum(gaps)
    tot = mp.mpf(0)
    for i in range(N):
        dist = mp.mpf(0)
        for m in range(1, N + 1):      # right
            dist += gaps[(i + m - 1) % N]
            tot += (-1) ** (m + 1) * _Zreg_mp(p, dist / L)
        dist = mp.mpf(0)
        for m in range(1, N + 1):      # left
            dist += gaps[(i - m) % N]
            tot += (-1) ** (m + 1) * _Zreg_mp(p, dist / L)
    return tot * L ** (-p) / N


def riesz_uniform(p, ell=1):
    return 2 * mp.mpf(ell) ** (-mp.mpf(p)) * mp.altzeta(p)


# fast float version via Euler-Maclaurin tail -------------------------------------------------
_B2J = [1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730, 7 / 6, -3617 / 510]


def _Zreg_np(p, a, M=24, J=7):
    """vectorised regularised Hurwitz zeta (float64), a > 0 array."""
    n = np.arange(M, dtype=float)
    head = np.sum((a[..., None] + n) ** (-p), axis=-1)
    b = a + M
    lb = np.log(b)
    if p == 1:
        tail = -lb
    else:
        tail = -np.expm1((1 - p) * lb) / (1 - p)
    tail = tail + 0.5 * b ** (-p)
    rising = p            # (p)_{1}
    fact = 2.0            # (2j)!
    for j in range(1, J + 1):
        tail = tail + _B2J[j - 1] / fact * rising * b ** (-p - 2 * j + 1)
        rising *= (p + 2 * j - 1) * (p + 2 * j)
        fact *= (2 * j + 1) * (2 * j + 2)
    return head + tail


def riesz_energy_np(gaps, p, M=24):
    gaps = np.asarray(gaps, float)
    N = len(gaps)
    L = gaps.sum()
    # right distances: D[i, m-1] = x_{i+m}-x_i, m = 1..N
    G = np.concatenate([gaps, gaps])
    cs = np.concatenate([[0.0], np.cumsum(G)])
    idx = np.arange(N)[:, None] + np.arange(1, N + 1)[None, :]
    D = cs[idx] - cs[np.arange(N)][:, None]
    sg = np.where(np.arange(1, N + 1) % 2 == 1, 1.0, -1.0)
    Zr = _Zreg_np(p, D / L, M=M)
    right = np.sum(Zr * sg[None, :])
    # left sums equal right sums after summing over i (finite reindexing), but compute anyway
    Gr = gaps[::-1]
    Gr2 = np.concatenate([Gr, Gr]); csr = np.concatenate([[0.0], np.cumsum(Gr2)])
    Dl = csr[idx] - csr[np.arange(N)][:, None]
    left = np.sum(_Zreg_np(p, Dl / L, M=M) * sg[None, :])
    return (right + left) * L ** (-p) / N


def riesz_energy_laplace_mp(gaps, p):
    """E_p = Gamma(p)^{-1} int_0^oo E_kappa(X) kappa^{p-1} dkappa, in the variable y = log(kappa/sc):
    = sc^p/Gamma(p) int_R E_{sc e^y}(X) e^{p y} dy  (integrand ~ e^{py} as y->-oo, double-exponential decay as y->+oo).
    E_kappa from the literal (cancellation-free) exponential energy."""
    p = mp.mpf(p)
    g = [mp.mpf(z) for z in gaps]
    L = mp.fsum(g)
    sc = len(g) / L
    def integrand(y):
        # small kappa: the N-term alternating block sum cancels to O(kappa L); raise precision accordingly.
        # For kappa < sc*e^-75, E_kappa = 1 - O(kappa L) = 1 to working precision (dps <= 30).
        if y < -75:
            return mp.exp(p * y)
        if y > ytop:      # E_kappa <= 2 exp(-kappa d_min) < 2 e^{-200}: drop
            return mp.mpf(0)
        extra = int(max(0, -float(y) / 2.302585) + 10)
        with mp.extradps(extra):
            kap = sc * mp.exp(y)
            val = exp_energy_direct_mp(g, kap) * mp.exp(p * y)
        return +val
    dmin = min(g)
    ytop = max(mp.log(200 / (sc * dmin)), mp.mpf(5))   # beyond this E_kappa <= 2 e^{-200}
    lo = mp.mpf(-75)
    pts = sorted(set([lo, mp.mpf(-40), mp.mpf(-20), mp.mpf(-10), mp.mpf(-5), mp.mpf(-2), mp.mpf(0), mp.mpf(2), mp.mpf(4)] +
                     ([ytop * k / 4 for k in range(1, 5)] if ytop > 4 else [])))
    pts = [z for z in pts if lo <= z < ytop]
    # tail y<-75 (kappa < sc e^-75): E_kappa = 1 to working precision, integral of e^{py} = e^{-75p}/p exactly
    I = mp.quad(integrand, pts + [ytop]) + mp.exp(p * lo) / p
    return I * sc ** p / mp.gamma(p)


# ----------------------------------------------------------------------------------------------
# Gaussian control kernel f(r) = exp(-a r^2) (direct image sum, float64)
# ----------------------------------------------------------------------------------------------
def gauss_energy_np(gaps, a, tol=1e-20):
    gaps = np.asarray(gaps, float)
    N = len(gaps); L = gaps.sum()
    x = np.concatenate([[0.0], np.cumsum(gaps)[:-1]])
    R = math.sqrt(-math.log(tol) / a)
    nper = int(math.ceil(R / L)) + 1
    js = np.arange(-nper * N, (nper + 1) * N)
    xj = x[js % N] + (js // N) * L
    sj = np.where(js % 2 == 0, 1.0, -1.0)
    tot = 0.0
    for i in range(N):
        mask = js != i
        r = xj[mask] - x[i]
        si = 1.0 if i % 2 == 0 else -1.0
        tot += -np.sum(si * sj[mask] * np.exp(-a * r * r))
    return tot / N


def exp_energy_direct_mp(gaps, kappa):
    """Literal definition without the '1 - Q/N' cancellation: E = (1/N) sum_i (Right_i + Left_i),
    Right_i = sum_{k>=1} (-1)^{k+1} e^{-k (x_{i+k}-x_i)} = sum_{m=1}^N (-1)^{m+1} e^{-k r_{i,m}} / (1 - e^{-kL})
    (block of N consecutive neighbours repeats with factor e^{-kL}, sign +1 since N even)."""
    N = len(gaps)
    kap = mp.mpf(kappa)
    L = mp.fsum(gaps)
    den = -mp.expm1(-kap * L)
    tot = mp.mpf(0)
    for i in range(N):
        dr = mp.mpf(0); dl = mp.mpf(0)
        for m in range(1, N + 1):
            dr += gaps[(i + m - 1) % N]
            dl += gaps[(i - m) % N]
            sg = 1 if m % 2 == 1 else -1
            tot += sg * (mp.exp(-kap * dr) + mp.exp(-kap * dl))
    return tot / den / N


def riesz_energy_np_acc(gaps, p, M=24):
    """Float64 Riesz energy with accurate neighbour distances: D[i,m-1] = sum_{l<m} g_{i+l} accumulated from the
    gaps themselves (no differencing of large cumulative positions, which lost relative accuracy for tiny gaps
    in riesz_energy_np)."""
    gaps = np.asarray(gaps, float)
    N = len(gaps)
    L = math.fsum(gaps)
    sg = np.where(np.arange(1, N + 1) % 2 == 1, 1.0, -1.0)
    rows = np.stack([np.roll(gaps, -i) for i in range(N)])          # row i: g_i, g_{i+1}, ...
    D = np.cumsum(rows, axis=1)
    rows_l = np.stack([np.roll(gaps[::-1], i) for i in range(N)])   # row i: g_{i-1}, g_{i-2}, ...
    Dl = np.cumsum(rows_l, axis=1)
    right = np.sum(_Zreg_np(p, D / L, M=M) * sg[None, :])
    left = np.sum(_Zreg_np(p, Dl / L, M=M) * sg[None, :])
    return (right + left) * L ** (-p) / N

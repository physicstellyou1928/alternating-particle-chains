"""Independent rigorous (Arb ball arithmetic) evaluation of the alternating-chain energy

    E_f(X) = -(1/N) sum_{i=0}^{N-1} sum_{j in Z, j != i} s_i s_j f(|x_i - x_j|),
    s_i = (-1)^i,  x_{i+N} = x_i + L,  N even,

for the Gaussian f(r) = exp(-a r^2) and for f(r) = r^{-2}.

Written from the definition only (no code from the repository).

Positions are given as python-flint fmpq rationals with 0 <= x_0 < ... < x_{N-1} < L
(the code also accepts unordered positions; it only needs 0 <= x_j < L for the tail bound).
`a` may be an exact arb or an arb ball (e.g. pi^2/(16 log 4)).

Two independent evaluations of the Gaussian energy:

 (D) real space:   E = -(1/N) sum_i sum_{j0} s_i s_{j0} sum_{|k|<=M, (j0,k)!=(i,0)} exp(-a (x_i-x_{j0}-kL)^2)
     + tail, |tail| <= (1/N) * N^2 * 2 * T_M,
       T_M := sum_{k>=M+1} exp(-a (kL-|d|)^2) <= sum_{n>=M} exp(-a L^2 n^2)
            <= exp(-a L^2 M^2) / (1 - exp(-2 a L^2 M))           (M>=1, |d|<L)
     because kL-|d| >= (k-1)L = nL, and n^2=(M+l)^2 >= M^2+2Ml.

 (F) Fourier (Poisson summation):
       K(t) = sum_n exp(-a (t+nL)^2) = (sqrt(pi/a)/L) sum_m exp(-pi^2 m^2/(a L^2)) e^{2 pi i m t/L},
       Q = sum_{i,j in cell} s_i s_j K(x_i-x_j) = (sqrt(pi/a)/L) sum_m w_m |S_m|^2,
       S_m = sum_j s_j e^{2 pi i m x_j / L},  w_m = qL^{m^2},  qL = exp(-pi^2/(a L^2)),
       E = 1 - Q/N   (the N removed self terms each equal f(0)=1).
     Truncation |m|<=Mf; |S_m|^2 <= N^2, so
       |tail of Q| <= (sqrt(pi/a)/L) * 2 * N^2 * qL^{(Mf+1)^2} / (1 - qL^{2(Mf+1)}).
     For L=4 this is q=exp(-pi^2/(16a)) and E = 1 - (sqrt(pi/a)/(4N)) R, R = sum_m q^{m^2}|S_m|^2.
"""
from flint import arb, acb, fmpq, ctx

PM1 = arb(0, 1)  # the ball [-1, 1]


def ball_err(x, bound):
    """x + [-bound, bound] (bound a nonnegative arb)."""
    return x + PM1 * bound


def signs(N):
    return [1 if j % 2 == 0 else -1 for j in range(N)]


def gauss_tail_direct(a, L, M, N):
    """Rigorous bound on |E_direct_truncated - E| (see module doc)."""
    aL2 = a * arb(L) ** 2
    T = (-aL2 * M * M).exp() / (1 - (-2 * aL2 * M).exp())
    return arb(2 * N) * T  # (1/N) * N^2 * 2 * T


def energy_gauss_direct(xs, L, a, M):
    N = len(xs)
    assert N % 2 == 0 and M >= 1
    for x in xs:
        assert 0 <= x < L
    s = signs(N)
    tot = arb(0)
    for i in range(N):
        for j0 in range(N):
            acc = arb(0)
            for k in range(-M, M + 1):
                if j0 == i and k == 0:
                    continue
                d = arb(xs[i] - xs[j0] - k * L)
                acc += (-a * d * d).exp()
            tot += s[i] * s[j0] * acc
    E = -tot / N
    return ball_err(E, gauss_tail_direct(a, L, M, N))


def S_m(xs, L, m):
    """Exact-input structure factor S_m = sum_j s_j exp(2 pi i m x_j/L) as acb."""
    N = len(xs)
    s = signs(N)
    re = arb(0)
    im = arb(0)
    for j in range(N):
        t = fmpq(2 * m) * xs[j] / L  # angle / pi, exact rational
        sn, cs = arb.sin_cos_pi_fmpq(t)
        re += s[j] * cs
        im += s[j] * sn
    return acb(re, im)


def absS2(xs, L, m):
    S = S_m(xs, L, m)
    re, im = S.real, S.imag
    return re * re + im * im  # NB: arb**2 is NaN on balls containing 0 in python-flint


def gauss_tail_fourier(a, L, Mf, N):
    """Rigorous bound on |Q_truncated - Q| (Q, not E)."""
    qL = (-arb.pi() ** 2 / (a * arb(L) ** 2)).exp()
    pref = (arb.pi() / a).sqrt() / L
    return pref * 2 * N * N * qL ** ((Mf + 1) ** 2) / (1 - qL ** (2 * (Mf + 1)))


def Q_gauss_fourier(xs, L, a, Mf):
    N = len(xs)
    pref = (arb.pi() / a).sqrt() / L
    c = -arb.pi() ** 2 / (a * arb(L) ** 2)
    R = absS2(xs, L, 0)
    for m in range(1, Mf + 1):
        R += (c * m * m).exp() * (absS2(xs, L, m) + absS2(xs, L, -m))
    return ball_err(pref * R, gauss_tail_fourier(a, L, Mf, N))


def energy_gauss_fourier(xs, L, a, Mf):
    N = len(xs)
    return 1 - Q_gauss_fourier(xs, L, a, Mf) / N


def diff_gauss_fourier(xs, ys, L, a, Mf):
    """E(xs) - E(ys) via a single Fourier sum of weight*(|S_m(ys)|^2-|S_m(xs)|^2)
    (avoids cancellation; same N for both)."""
    N = len(xs)
    assert len(ys) == N
    pref = (arb.pi() / a).sqrt() / L
    c = -arb.pi() ** 2 / (a * arb(L) ** 2)
    D = absS2(ys, L, 0) - absS2(xs, L, 0)
    for m in range(1, Mf + 1):
        D += (c * m * m).exp() * (absS2(ys, L, m) + absS2(ys, L, -m)
                                   - absS2(xs, L, m) - absS2(xs, L, -m))
    # tails of two sums, each bounded by gauss_tail_fourier
    return ball_err(pref * D / N, 2 * gauss_tail_fourier(a, L, Mf, N) / N)


# ---------------------------------------------------------------- r^{-2}
def energy_inv2_closed(xs, L):
    """f(r)=r^{-2}: sum_{k in Z} (d+kL)^{-2} = (pi/L)^2 / sin^2(pi d/L)  (d not in LZ),
    sum_{k!=0} (kL)^{-2} = pi^2/(3 L^2)."""
    N = len(xs)
    s = signs(N)
    pi = arb.pi()
    tot = arb(N) * pi ** 2 / (3 * arb(L) ** 2)  # self-image terms i=j0, k!=0 (s_i^2=1)
    for i in range(N):
        for j0 in range(N):
            if i == j0:
                continue
            t = (xs[i] - xs[j0]) / L
            sn = arb.sin_pi_fmpq(t)
            tot += s[i] * s[j0] * (pi / L) ** 2 / (sn * sn)
    return -tot / N


def energy_inv2_hurwitz(xs, L):
    """Same quantity, independently via Hurwitz zeta:
    sum_{k in Z} (d+kL)^{-2} = L^{-2} [zeta(2, u) + zeta(2, 1-u)],  u = frac(d/L) in (0,1);
    self terms: 2 zeta(2) / L^2."""
    N = len(xs)
    s = signs(N)
    tot = arb(N) * 2 * arb(2).zeta() / arb(L) ** 2
    for i in range(N):
        for j0 in range(N):
            if i == j0:
                continue
            u = (xs[i] - xs[j0]) / L
            u = u - (u.p // u.q)  # fractional part in [0,1)
            assert 0 < u < 1
            tot += s[i] * s[j0] * (arb(2).zeta(arb(u)) + arb(2).zeta(arb(1 - u))) / arb(L) ** 2
    return -tot / N


def fq(x):
    return fmpq(x) if not isinstance(x, fmpq) else x


def cell(*vals):
    """Positions from python Fractions/ints/strings like '3/2'."""
    out = []
    for v in vals:
        if isinstance(v, str) and '/' in v:
            p, q = v.split('/')
            out.append(fmpq(int(p), int(q)))
        else:
            out.append(fmpq(v))
    return out


def ipow(x, n):
    """x**n for integer n>=0 by repeated squaring with multiplications only
    (python-flint's arb**int can return NaN for balls containing 0)."""
    r = arb(1)
    b = x
    while n:
        if n & 1:
            r = r * b
        b = b * b
        n >>= 1
    return r

#!/usr/bin/env python3
"""Independent checks supporting the literature/significance assessment.

Part A (Arb ball arithmetic, certified): E(U), E(X) for f(r)=exp(-r^2/4), N=L=4,
  directly from the BKN definition (all periodic images, rigorous tail bound),
  and cross-checked with an independently derived Poisson/Fourier formula.
Part B (Arb, certified): the "E <= f(0)" structure: for the Gaussian, E = 1 - Q/N
  with Q = sum_{i,j} s_i s_j K_L(x_i-x_j) >= 0, and E(U_h) -> 1 = sup as density -> infinity.
Part C (floating point / mpmath): mapping of the BKN particle energy to the sharp-interface
  spin functional of Giuliani-Lebowitz-Lieb / Butta-Esposito-Giuliani-Marra:
   C1: 4Q = 2 kappa L - kappa^2 <h, K*h>   (exponential kernel, periodic)
   C2: BEGM e(h) of Eq.(2.6) (tau=0, lambda=m=gamma=1, mu=delta_kappa) equals the
       specific energy (1/2)<h,K*h>/L of the equal-block profile;
   C3: BEGM Eq.(2.4) with OPEN boundary conditions on random profiles (numerical);
       periodic analogue (1/2)<h,K*h> >= sum_j d_j e(d_j)  <=>  Q <= sum_j tanh(kappa d_j/2).
   C4: Gaussian domain-wall identity Q = (1/4) int_0^L int_R h(s)h(t)(-f''(s-t)) dt ds.
"""
import math, random, sys
from flint import arb, ctx
import mpmath as mp

ctx.prec = 200

def arb_exp(x):
    return arb(x).exp()

# ---------------- Part A ----------------
def E_direct_arb(xs, L, a, M=12):
    """BKN energy E = -(1/N) sum_i sum_{j != i} s_i s_j exp(-a |x_i-x_j|^2), images |n|<=M,
    plus rigorous tail bound for |n|>M. xs are exact rationals given as (num,den)."""
    N = len(xs)
    X = [arb(p) / q for (p, q) in xs]
    Larb = arb(L)
    tot = arb(0)
    for i in range(N):
        for j in range(N):
            for n in range(-M, M + 1):
                if n == 0 and i == j:
                    continue
                d = X[j] + n * Larb - X[i]
                s = 1 if (i + j) % 2 == 0 else -1
                tot += s * (-(arb(a)) * d * d).exp()
    E = -tot / N
    # tail: |n|>M => |d| >= (|n|-1)L ; N^2 pairs per n, both signs of n; divide by N
    tail = arb(0)
    for n in range(M + 1, M + 60):
        tail += 2 * N * (-(arb(a)) * ((n - 1) * L) ** 2).exp()
    # remaining terms n >= M+60 are below exp(-a*(M+59)^2 L^2) * geometric factor; add generous bound
    tail += arb(10) ** (-1000)
    return E + arb(0, tail.upper())  # widen ball by tail radius

def E_fourier_arb(xs, L, a, M=40):
    """Independent Poisson formula: periodized kernel K_L(t)=sum_n exp(-a(t+nL)^2)
    = (1/L) sqrt(pi/a) sum_m exp(-pi^2 m^2/(a L^2)) cos(2 pi m t/L).
    Q = sum_{i,j} s_i s_j K_L(x_i-x_j) = (1/L) sqrt(pi/a) sum_m w_m |S_m|^2,
    S_m = sum_j s_j exp(2 pi i m x_j/L);  E = f(0) - Q/N = 1 - Q/N."""
    N = len(xs)
    X = [arb(p) / q for (p, q) in xs]
    pi = arb.pi()
    Q = arb(0)
    for m in range(-M, M + 1):
        w = (-(pi * pi) * m * m / (arb(a) * L * L)).exp()
        re = arb(0); im = arb(0)
        for j in range(N):
            s = 1 if j % 2 == 0 else -1
            th = 2 * pi * m * X[j] / L
            re += s * th.cos(); im += s * th.sin()
        Q += w * (re * re + im * im)
    Q = Q * (pi / arb(a)).sqrt() / L
    # tail |m|>M: |S_m|^2 <= N^2, weights decay super-geometrically
    tail = arb(0)
    for m in range(M + 1, M + 40):
        tail += 2 * N * N * (-(pi * pi) * m * m / (arb(a) * L * L)).exp()
    tail = tail * (pi / arb(a)).sqrt() / L + arb(10) ** (-500)
    Q = Q + arb(0, tail.upper())
    return 1 - Q / N, Q

print("=== Part A: certified energies, f(r)=exp(-r^2/4), N=L=4 ===")
U = [(0, 1), (1, 1), (2, 1), (3, 1)]
Xc = [(0, 1), (3, 2), (2, 1), (5, 2)]
a = arb(1) / 4
EU_d = E_direct_arb(U, 4, a); EX_d = E_direct_arb(Xc, 4, a)
EU_f, QU = E_fourier_arb(U, 4, a); EX_f, QX = E_fourier_arb(Xc, 4, a)
print("E(U) direct :", EU_d.str(20, radius=True))
print("E(U) Fourier:", EU_f.str(20, radius=True))
print("E(X) direct :", EX_d.str(20, radius=True))
print("E(X) Fourier:", EX_f.str(20, radius=True))
diff = EU_d - EX_d
print("E(U)-E(X)   :", diff.str(20, radius=True), " certified > 0:", diff > 0, "; > 1/36:", diff > arb(1) / 36)
print("direct/Fourier overlap U:", EU_d.overlaps(EU_f), " X:", EX_d.overlaps(EX_f))
print("q = exp(-pi^2/(16a)) =", (-(arb.pi() ** 2) / (16 * a)).exp().str(15), "; 8q^3+q^4<1:", (8 * (-(arb.pi() ** 2) / (16 * a)).exp() ** 3 + (-(arb.pi() ** 2) / (16 * a)).exp() ** 4) < 1)

# ---------------- Part B ----------------
print("\n=== Part B: E = f(0) - Q/N with Q >= 0 (positive-definite periodized Gaussian) ===")
print("Q(U) =", QU.str(15, radius=True), "  Q(X) =", QX.str(15, radius=True))
print("Uniform chain at increasing density, f(r)=exp(-r^2/4) fixed, spacing h, b = h^2/4:")
for (hn, hd) in [(4, 1), (2, 1), (3, 2), (1, 1), (3, 4), (1, 2)]:
    h = arb(hn) / hd
    # E(U_h) = 2 sum_{m>=1} (-1)^{m+1} exp(-a m^2 h^2): use 4-site cell with spacing h
    xs = [(0, 1), (hn, hd), (2 * hn, hd), (3 * hn, hd)]
    Eh, Qh = E_fourier_arb(xs, 4 * hn / hd, a)
    print(f"  h={hn}/{hd}: b=a h^2={float(a.mid()) * (hn / hd) ** 2:.4f}  E(U_h) = {Eh.str(15)}   1-E(U_h) = {(1 - Eh).str(6)}")
print("(sup over all configurations of E is f(0)=1 for the Gaussian, so at high density the")
print(" equally spaced chain is within a tiny margin of the WORST possible energy.)")

# ---------------- Part C ----------------
print("\n=== Part C: sharp-interface mapping (floating point, mpmath 30 digits) ===")
mp.mp.dps = 30

def Kexp(t, kap, L):
    t = t % L
    return (mp.e ** (-kap * t) + mp.e ** (-kap * (L - t))) / (1 - mp.e ** (-kap * L))

def Q_exp(x, kap, L):
    N = len(x)
    return mp.fsum(((-1) ** (i + j)) * Kexp(x[i] - x[j], kap, L) for i in range(N) for j in range(N))

def pair_int(a1, a2, b1, b2, kap):
    """int_{a1}^{a2} int_{b1}^{b2} exp(-kap|s-t|) dt ds for intervals that are identical or disjoint."""
    if a1 == b1 and a2 == b2:
        l = a2 - a1
        return 2 * l / kap - 2 * (1 - mp.e ** (-kap * l)) / kap ** 2
    if b1 >= a2:
        return mp.e ** (-kap * (b1 - a2)) * (1 - mp.e ** (-kap * (a2 - a1))) * (1 - mp.e ** (-kap * (b2 - b1))) / kap ** 2
    if a1 >= b2:
        return pair_int(b1, b2, a1, a2, kap)
    raise ValueError("overlap")

def hKh_periodic(x, kap, L, nimg=60):
    N = len(x)
    ints = [(x[i], x[i + 1] if i + 1 < N else L, (-1) ** i) for i in range(N)]
    tot = mp.mpf(0)
    for (a1, a2, sa) in ints:
        for n in range(-nimg, nimg + 1):
            for (b1, b2, sb) in ints:
                tot += sa * sb * pair_int(a1, a2, b1 + n * L, b2 + n * L, kap)
    return tot

def hKh_open(x, kap, L):
    N = len(x)
    ints = [(x[i], x[i + 1] if i + 1 < N else L, (-1) ** i) for i in range(N)]
    return mp.fsum(sa * sb * pair_int(a1, a2, b1, b2, kap) for (a1, a2, sa) in ints for (b1, b2, sb) in ints)

def e_begm(h, kap):
    return (1 - mp.tanh(kap * h / 2) / (kap * h / 2)) / kap

random.seed(12345)
worst_C1 = 0; worst_C3p = mp.inf; worst_C3o = mp.inf
for trial in range(25):
    N = random.choice([2, 4, 6, 8])
    L = mp.mpf(random.uniform(0.5, 6.0)) * N / 2
    kap = mp.mpf(random.uniform(0.2, 3.0))
    cuts = sorted(random.uniform(0, 1) for _ in range(N - 1))
    x = [mp.mpf(0)] + [mp.mpf(c) * L for c in cuts]
    d = [x[i + 1] - x[i] for i in range(N - 1)] + [L - x[-1]]
    Q = Q_exp(x, kap, L)
    hk = hKh_periodic(x, kap, L)
    worst_C1 = max(worst_C1, abs(4 * Q - (2 * kap * L - kap ** 2 * hk)))
    # periodic block bound and its particle form
    lhs = hk / 2; rhs = mp.fsum(dj * e_begm(dj, kap) for dj in d)
    tsum = mp.fsum(mp.tanh(kap * dj / 2) for dj in d)
    worst_C3p = min(worst_C3p, lhs - rhs)
    assert abs((lhs - rhs) - (tsum - Q) * 2 / kap ** 2) < mp.mpf(10) ** -20, "equivalence fails"
    # open boundary conditions on [0,L] (BEGM Eq. (2.4) literally, tau=0)
    worst_C3o = min(worst_C3o, hKh_open(x, kap, L) / 2 - rhs)
print("C1 max |4Q - (2 kappa L - kappa^2 <h,K*h>)| over 25 random cells:", mp.nstr(worst_C1, 5))
print("C3 periodic: min over trials of [(1/2)<h,K*h> - sum d_j e(d_j)] =", mp.nstr(worst_C3p, 8), "(>=0 expected)")
print("   and identity (1/2)<h,K*h> - sum d e(d) = (2/kappa^2)(sum tanh(kappa d/2) - Q) verified to 1e-20")
print("C3 open b.c. (BEGM (2.4) literally): min [(1/2)int_0^L int_0^L - sum h_j e(h_j)] =", mp.nstr(worst_C3o, 8))
# C2: specific energy of equal blocks
for (h, kap) in [(1.0, 1.0), (0.3, 2.0), (2.5, 0.7)]:
    h = mp.mpf(h); kap = mp.mpf(kap)
    x = [mp.mpf(0), h]; L = 2 * h
    print(f"C2 h={h}, kappa={kap}: (1/2)<h,K*h>/L = {mp.nstr(hKh_periodic(x, kap, L) / 2 / L, 15)} ; BEGM e(h) = {mp.nstr(e_begm(h, kap), 15)} ; Q/N = {mp.nstr(Q_exp(x, kap, L) / 2, 15)} ; tanh(kh/2) = {mp.nstr(mp.tanh(kap * h / 2), 15)}")

# C4: Gaussian identity via quadrature
def gauss_Q(x, a, L, nimg=30):
    N = len(x)
    return mp.fsum(((-1) ** (i + j)) * mp.e ** (-a * (x[i] - x[j] + n * L) ** 2) for i in range(N) for j in range(N) for n in range(-nimg, nimg + 1))

def gauss_hfh(x, a, L, nimg=12):
    """(1/4) int_0^L ds int_R dt h(s) h(t) (-f''(s-t)),  -f''(r) = (2a - 4 a^2 r^2) exp(-a r^2).
    Inner integral over an interval [b1,b2] of -f''(s-t) dt equals f'(s-b2) - f'(s-b1)... computed in closed form:
    int_{b1}^{b2} -f''(s-t) dt = [f'(s-t)]_{t=b1}^{b2} = f'(s-b2) - f'(s-b1), f'(r) = -2 a r exp(-a r^2)."""
    N = len(x)
    ints = [(x[i], x[i + 1] if i + 1 < N else L, (-1) ** i) for i in range(N)]
    fp = lambda r: -2 * a * r * mp.e ** (-a * r * r)
    def inner(s):
        return mp.fsum(sb * (fp(s - (b2 + n * L)) - fp(s - (b1 + n * L))) for (b1, b2, sb) in ints for n in range(-nimg, nimg + 1))
    tot = mp.fsum(sa * mp.quad(lambda s: inner(s), [a1, a2]) for (a1, a2, sa) in ints)
    return tot / 4

mp.mp.dps = 20
for (x, a_, L) in [([0, 1.5, 2, 2.5], 0.25, 4), ([0, 1, 2, 3], 0.25, 4), ([0, 0.3, 1.7, 2.2, 3.9, 4.4], 0.6, 6)]:
    x = [mp.mpf(v) for v in x]
    Qg = gauss_Q(x, mp.mpf(a_), mp.mpf(L)); Hg = gauss_hfh(x, mp.mpf(a_), mp.mpf(L))
    print(f"C4 Gaussian a={a_}, L={L}, x={[float(v) for v in x]}: Q(direct)={mp.nstr(Qg, 14)}  (1/4)<h,(-f'')*h>={mp.nstr(Hg, 14)}  E=1-Q/N={mp.nstr(1 - Qg / len(x), 14)}")
print("done")

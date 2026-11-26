#!/usr/bin/env python3
"""Independent Arb (ball arithmetic) certification of claim (T1) directly from
the energy of Betermin-Knuepfer-Nolte (JSP 181 (2020), Def. 2.1; arXiv v3):

  A_N^rho = {(x_k)_{k in Z}: x_0=0, x_k<x_{k+1}, x_{k+N}=x_k+N/rho},
  eps_k = 1 (k odd), 2 (k even),
  E_F(X) = (1/N) sum_{n=1}^{N} sum_{k in Z, k != n} f_{eps_n eps_k}(x_k - x_n),
  Conjecture 2.7: F = (f11, f22, f12) = (-f, -f, f), f(r) = F(r^2), F CM.

Here f(r) = exp(-r^2/4)  (F(t) = exp(-t/4) = Laplace transform of delta_{1/4}).
Two independent evaluations:
  (A) direct real-space lattice sum, literally the BKN double sum with
      n = 1..N and the BKN species labels, plus a rigorous tail ball;
  (B) Poisson/theta (Fourier) representation with rigorous tail ball.
Also: closed form for e^rho, repo's Fourier inequality, and rigorous
enclosures of p0 (zeta(1+p)+1 = 2^(1+p)) and p1 (zeta(p) = 2^p).
"""
from flint import arb, acb, ctx
import math

ctx.prec = 256

def f(x):                       # f(r) = exp(-r^2/4), x an arb
    return (-(x * x) / 4).exp()

def eps(k):                     # BKN species label
    return 1 if k % 2 else 2

def fab(a, b, x):               # F = (f11, f22, f12) = (-f, -f, f); f21 := f12
    return -f(x) if a == b else f(x)

def pos(cell, L, k):            # x_k for the N-periodic extension of the cell
    N = len(cell)
    q, r = divmod(k, N)
    return cell[r] + L * q

def tail_bound(t0):             # sum_{t >= t0} exp(-t^2/4) <= e^{-t0^2/4}/(1-e^{-t0/2})
    t0 = arb(t0)
    return (-(t0 * t0) / 4).exp() / (1 - (-t0 / 2).exp())

def E_direct(cell, L, K=120):
    """BKN E_F literally: (1/N) sum_{n=1}^N sum_{k != n, |k-n|<=K} + tail ball."""
    N = len(cell)
    rho_inv = arb(L) / N
    tot = arb(0)
    for n in range(1, N + 1):
        xn = pos(cell, L, n)
        for k in range(n - K, n + K + 1):
            if k == n:
                continue
            tot += fab(eps(n), eps(k), pos(cell, L, k) - xn)
    tot /= N
    # for |k-n| = j > K:  |x_k - x_n| >= (j - N + 1) * L/N ; here L/N = 1/rho
    assert L == N, "tail bound below written for rho = 1"
    tb = 2 * tail_bound(K - N + 2)
    return tot + arb(0, tb.mid() + tb.rad())     # add ball of radius >= tail

def E_fourier(cell, L, a=arb(1) / 4, K=40):
    """E = f(0) - (sqrt(pi/a)/(N L)) sum_k q^{k^2} |S_k|^2, q = exp(-pi^2/(a L^2))."""
    N = len(cell)
    s = [(-1) ** j for j in range(N)]
    q = (-(arb.pi() ** 2) / (a * L * L)).exp()
    R = arb(0)
    for k in range(-K, K + 1):
        Sk = acb(0)
        for j in range(N):
            Sk += s[j] * (acb(0, 2) * arb.pi() * k * cell[j] / L).exp()
        R += q ** (k * k) * abs(Sk) ** 2
    tb = 2 * N * N * q ** ((K + 1) ** 2) / (1 - q)
    R += arb(0, tb.mid() + tb.rad())
    return 1 - (arb.pi() / a).sqrt() / (N * L) * R, q

def show(name, x):
    print(f"  {name:38s} = {x.str(30, radius=True)}")

h = arb(1) / 2
U4 = [arb(0), arb(1), arb(2), arb(3)]
X4 = [arb(0), 3 * h, arb(2), 5 * h]

print("== (A) direct BKN double sum, rho = 1, f = exp(-r^2/4)")
res = {}
for reps in (1, 2, 3, 5, 10):
    N = 4 * reps
    U = [arb(i) for i in range(N)]
    X = [X4[i % 4] + 4 * (i // 4) for i in range(N)]
    eU, eX = E_direct(U, N), E_direct(X, N)
    res[N] = (eU, eX)
    show(f"N={N:2d}  E(e^rho)", eU)
    show(f"N={N:2d}  E(X repeated)", eX)
    d = eU - eX
    show(f"N={N:2d}  E(e^rho)-E(X)", d)
    print(f"        certified E(X) < E(e^rho): {bool(d > 0)}")
    # membership of X in A_N^1: x_0 = 0, strictly increasing, x_{k+N} = x_k + N
    gaps = [X[(i + 1)] - X[i] if i + 1 < N else X[0] + N - X[i] for i in range(N)]
    assert X[0] == 0 and all(g > 0 for g in gaps)

print("\n== (B) Fourier / theta representation, N = L = 4, a = 1/4")
eUf, q = E_fourier(U4, 4)
eXf, _ = E_fourier(X4, 4)
show("q = exp(-pi^2/4)", q)
show("E(U)  Fourier", eUf)
show("E(X)  Fourier", eXf)
show("E(U)-E(X) Fourier", eUf - eXf)
print("  (A) and (B) balls overlap:",
      bool(eUf.overlaps(res[4][0])), bool(eXf.overlaps(res[4][1])))

print("\n== (C) closed form E(e^1) = 2 sum_{j>=1} (-1)^{j+1} exp(-j^2/4)")
cf = arb(0)
for j in range(1, 200):
    cf += 2 * (-1) ** (j + 1) * f(arb(j))
cf += arb(0, 1e-300)
show("closed form", cf)
print("  overlaps (A):", bool(cf.overlaps(res[4][0])))

print("\n== (D) repo's Fourier argument ingredients")
S1 = acb(0)
for j in range(4):
    S1 += (-1) ** j * (acb(0, 1) * arb.pi() * X4[j] / 2).exp()
show("|S_1(X)|^2", abs(S1) ** 2)
lhs = 32 * q ** 4 / (1 - q ** 4)
show("32 q^4/(1-q^4)", lhs)
show("4 q", 4 * q)
print("  32q^4/(1-q^4) < 4q certified:", bool(lhs < 4 * q), "  q <= 1/4:", bool(q < arb(1) / 4))

print("\n== (E) rigorous enclosures of BKN constants")
def bisect(g, lo, hi, it=60):
    lo, hi = arb(lo), arb(hi)
    glo, ghi = g(lo), g(hi)
    assert (glo > 0 and ghi < 0) or (glo < 0 and ghi > 0)
    sgn_lo = glo > 0
    for _ in range(it):
        mid = (lo + hi) / 2
        gm = g(mid)
        if gm > 0:
            (lo, hi) = (mid, hi) if sgn_lo else (lo, mid)
        elif gm < 0:
            (lo, hi) = (lo, mid) if sgn_lo else (mid, hi)
        else:
            break
    return lo, hi
g0 = lambda p: (1 + p).zeta() + 1 - arb(2) ** (1 + p)     # (2.3)
g1 = lambda p: p.zeta() - arb(2) ** p                      # Cor 2.3
lo, hi = bisect(g0, 0.5, 0.9)
print(f"  p0 in [{lo.mid().str(12)}, {hi.mid().str(12)}]  (BKN: p0 ~ 0.655)")
lo1, hi1 = bisect(g1, 1.2, 2.0)
print(f"  p1 in [{lo1.mid().str(12)}, {hi1.mid().str(12)}]  (BKN: p1 ~ 1.46498)")
print("  sign of 2 - 2^(1-p) zeta(p)  (coefficient of r^-p in BKN's F(r), eq. (2.1),")
print("  for the Riesz triple with the natural splitting Phi12+ = r^-p, Phi11- = Phi22- = r^-p):")
for p in (1.05, 1.2, 1.4, 1.46, 1.47, 1.6, 2.0):
    c = 2 - arb(2) ** (1 - arb(p)) * arb(p).zeta()
    print(f"    p = {p:4.2f}:  {c.str(8)}")

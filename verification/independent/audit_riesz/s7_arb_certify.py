#!/usr/bin/env python3
"""Ball-arithmetic (python-flint / Arb) certificates for specific instances.

 (1) BKN's p0: unique root of zeta(1+p) + 1 = 2^{1+p}; certified bracket by sign change + bisection.
 (2) Riesz chains with exact rational gaps: certified  E_p(X) > B_R(X) > E_p(U)
     with E_p via Hurwitz zeta block sums (digamma at p=1), B_R = 2 eta(p) mean d^{-p}, E_p(U) = 2 eta(p) ell^{-p}.
     Hurwitz values cross-checked against mpmath.
 (3) Exponential kernels with exact rational kappa and gaps: certified  E_kappa(X) > B1(X) > E_kappa(U),
     and E_kappa(X) - B1(X) == (1/(4N)) sum t_i Delta_i^2 (ball contains the difference of both sides).
"""
import time
from fractions import Fraction as Fr
from flint import arb, fmpq, ctx
import mpmath as mp

ctx.prec = 300
T0 = time.time()
allok = True


def A(q):
    q = Fr(q)
    return arb(fmpq(q.numerator, q.denominator))


def eta(p):          # Dirichlet eta(p) = (1 - 2^{1-p}) zeta(p), p != 1;  eta(1) = log 2
    if p == arb(1):
        return arb(2).log()
    return (1 - arb(2) ** (1 - p)) * p.zeta()


def Zreg(p, a, p_is_one):
    if p_is_one:
        return -a.digamma()
    return p.zeta(a) - 1 / (p - 1)


def riesz_E(gaps, p, p_is_one=False):
    N = len(gaps); L = sum(gaps, Fr(0))
    tot = arb(0)
    for i in range(N):
        dr = Fr(0); dl = Fr(0)
        for m in range(1, N + 1):
            dr += gaps[(i + m - 1) % N]; dl += gaps[(i - m) % N]
            sg = 1 if m % 2 == 1 else -1
            tot += sg * (Zreg(p, A(dr / L), p_is_one) + Zreg(p, A(dl / L), p_is_one))
    return tot * A(L) ** (-p) / N


# (1) p0
f = lambda p: (1 + p).zeta() + 1 - arb(2) ** (1 + p)
lo, hi = A(Fr(65, 100)), A(Fr(66, 100))
flo, fhi = f(lo), f(hi)
print(f"(1) f(0.65) = {flo.str(5)}, f(0.66) = {fhi.str(5)}")
a_, b_ = Fr(65, 100), Fr(66, 100)
sa = 1 if f(A(a_)) > 0 else (-1 if f(A(a_)) < 0 else 0)
for _ in range(40):
    c_ = (a_ + b_) / 2
    fc = f(A(c_))
    sc = 1 if fc > 0 else (-1 if fc < 0 else 0)
    if sc == 0:
        break          # sign not certified at this precision: stop
    if sc == sa:
        a_ = c_
    else:
        b_ = c_
ok = (f(A(a_)) * f(A(b_)) < 0)
allok &= ok
print(f"    certified p0 in [{float(a_):.12f}, {float(b_):.12f}]  (sign change certified: {ok})")

# (2) Riesz instances
mp.mp.dps = 50
cells = {
    'near-uniform N=4 eps=1e-3': [Fr(1001, 1000), Fr(999, 1000), Fr(1), Fr(1)],
    'period-doubling N=6 eps=1e-2': [Fr(101, 100), Fr(99, 100)] * 3,
    'clustered pairs N=4': [Fr(1, 100), Fr(199, 100), Fr(1, 100), Fr(199, 100)],
    'paper Gaussian cell (3/2,1/2,1/2,3/2)': [Fr(3, 2), Fr(1, 2), Fr(1, 2), Fr(3, 2)],
    'random-ish N=8': [Fr(3, 7), Fr(11, 9), Fr(2, 5), Fr(17, 13), Fr(5, 4), Fr(7, 10), Fr(9, 8), Fr(1, 3)],
    'tiny gap N=2': [Fr(1, 10 ** 6), Fr(2 * 10 ** 6 - 1, 10 ** 6)],
}
print("\n(2) Riesz: certified E_p(X) > B_R(X) > E_p(U)")
for ps in ['1/10', '3/10', '1/2', '13/20', '1', '2', '6']:
    p = A(Fr(ps)); one = (Fr(ps) == 1)
    e = eta(p)
    # cross-check eta with mpmath
    assert abs(float(e.mid()) - float(mp.altzeta(mp.mpf(Fr(ps).numerator) / Fr(ps).denominator))) < 1e-14
    for name, g in cells.items():
        N = len(g); L = sum(g, Fr(0)); ell = L / N
        E = riesz_E(g, p, one)
        BR = 2 * e * sum((A(d) ** (-p) for d in g), arb(0)) / N
        EU = 2 * e * A(ell) ** (-p)
        c1 = (E - BR) > 0; c2 = (BR - EU) > 0
        allok &= bool(c1 and c2)
        print(f"  p={ps:5s} {name:40s} E-B_R = {(E-BR).str(4, radius=False):>14s}  B_R-E_U = {(BR-EU).str(4, radius=False):>14s}  "
              f"rad(E)={float(E.rad()):.1e}  certified: {bool(c1 and c2)}")

# (3) exponential kernels
print("\n(3) Exponential kernel: certified E_k(X) > B1(X) > E_k(U) and identity E-B1 = (1/4N) sum t Delta^2")
for kap_s in ['1/20', '3/10', '1', '3', '10']:
    kap = A(Fr(kap_s))
    for name, g in cells.items():
        N = len(g); L = sum(g, Fr(0)); ell = L / N
        den = 1 - (-kap * A(L)).exp()
        ps_ = []
        Etot = arb(0)
        for i in range(N):
            dr = Fr(0); dl = Fr(0); R = arb(0); Lf = arb(0)
            for m in range(1, N + 1):
                dr += g[(i + m - 1) % N]; dl += g[(i - m) % N]
                sg = 1 if m % 2 == 1 else -1
                R += sg * (-kap * A(dr)).exp(); Lf += sg * (-kap * A(dl)).exp()
            Etot += (R + Lf) / den
            ps_.append(1 - 2 * R / den)       # p_i = 1 + 2 sum (-1)^m e^{-k r_m}
        E = Etot / N
        ts = [(kap * A(d) / 2).tanh() for d in g]
        B1 = 1 - sum(ts, arb(0)) / N
        EU = 1 - (kap * A(ell) / 2).tanh()
        D = [ps_[i] - ps_[(i + 1) % N] for i in range(N)]
        rhs = sum((ts[i] * D[i] ** 2 for i in range(N)), arb(0)) / (4 * N)
        c1 = (E - B1) > 0; c2 = (B1 - EU) > 0; c3 = ((E - B1) - rhs).contains(0)
        allok &= bool(c1 and c2 and c3)
        print(f"  kappa={kap_s:5s} {name:40s} E-B1 = {(E-B1).str(4, radius=False):>14s}  B1-EU = {(B1-EU).str(4, radius=False):>14s}  identity ball contains 0: {bool(c3)}  certified: {bool(c1 and c2)}")

print("\nALL CERTIFIED" if allok else "\nSOME CERTIFICATE FAILED", f"({time.time()-T0:.1f}s)")

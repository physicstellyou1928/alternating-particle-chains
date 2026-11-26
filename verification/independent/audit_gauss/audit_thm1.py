#!/usr/bin/env python3
"""Independent audit of Theorem 1 (Gaussian counterexample), paper.tex.

Everything here is written from the definitions:
  E_f(X) = -(1/N) sum_{i=0}^{N-1} sum_{j in Z, j != i} s_i s_j f(|x_i - x_j|),
  s_i = (-1)^i, x_{i+N} = x_i + L,  N = L = 4.

Sections
  A. sympy: Fourier coefficient of the period-4 Gaussian sum.
  B. sympy: S_m(U), S_m(X) by residue class of m mod 8 (exact).
  C. mpmath (60 digits): direct real-space energies vs Fourier formula
     E = 1 - sqrt(pi/a)/16 * R, at a = 1/4; compare with paper numbers.
  D. Arb (python-flint): certified enclosures of E(U), E(X) with a rigorous
     Fourier tail bound, and certified E(U) - E(X) > 0.
  E. sympy/Arb: R(U) bound and the inequality 32q^4/(1-q^4) < 4q <=> 8q^3+q^4<1.
  F. Species decomposition (zh table) and the README energy drop.
  G. The eps*r^{-2} perturbation: exact E_g(U), E_g(X) for g=r^{-2}, threshold eps*.
  H. Range of a for which E(X) < E(U) actually holds (beyond q <= 1/4).
"""
import sympy as sp
import mpmath as mp
from flint import arb, ctx

mp.mp.dps = 60
ctx.prec = 300

print("=" * 72)
print("A. Fourier coefficient of K(t) = sum_n exp(-a (t+4n)^2)")
t = sp.symbols('t', real=True)
a = sp.symbols('a', positive=True)
m = sp.symbols('m', integer=True)
# c_m = (1/4) int_0^4 K(t) e^{-i pi m t/2} dt = (1/4) int_R exp(-a t^2) e^{-i pi m t /2} dt
cm = sp.integrate(sp.exp(-a * t**2) * sp.exp(-sp.I * sp.pi * m * t / 2), (t, -sp.oo, sp.oo)) / 4
cm = sp.simplify(cm)
claimed = sp.sqrt(sp.pi / a) / 4 * sp.exp(-sp.pi**2 * m**2 / (16 * a))
print("sympy c_m        =", cm)
print("claimed c_m      =", claimed)
print("difference simp  =", sp.simplify(cm - claimed))
# numerical spot check of the Fourier series of K against direct sum
mp.mp.dps = 40
aa = mp.mpf(1) / 4
q = mp.e ** (-mp.pi**2 / (16 * aa))
for tt in [mp.mpf('0'), mp.mpf('0.37'), mp.mpf('1.5'), mp.mpf('2.9')]:
    Kd = mp.nsum(lambda n: mp.e ** (-aa * (tt + 4 * n) ** 2), [-mp.inf, mp.inf])
    Kf = mp.sqrt(mp.pi / aa) / 4 * mp.nsum(lambda k: q ** (k * k) * mp.cos(mp.pi * k * tt / 2), [-mp.inf, mp.inf])
    print(f"  t={mp.nstr(tt,4)}: direct K={mp.nstr(Kd,30)}  Fourier={mp.nstr(Kf,30)}  diff={mp.nstr(Kd-Kf,3)}")

print("=" * 72)
print("B. Structure factors S_m(Y) = sum_j (-1)^j exp(i pi m y_j / 2)")
U = [0, 1, 2, 3]
X = [0, sp.Rational(3, 2), 2, sp.Rational(5, 2)]


def S(m_, Y):
    return sp.nsimplify(sp.simplify(sp.expand_complex(sum((-1) ** j * sp.exp(sp.I * sp.pi * m_ * y / 2) for j, y in enumerate(Y)))))


print(" m | S_m(U)   |S_m(U)|^2 | S_m(X)                  |S_m(X)|^2")
for mm in range(-9, 10):
    su, sx = S(mm, U), S(mm, X)
    print(f"{mm:3d} | {str(su):8s} {str(sp.simplify(sp.Abs(su)**2)):9s} | {str(sp.simplify(sx)):22s} {sp.simplify(sp.expand(sx*sp.conjugate(sx)))}")
# general residue classes: S_m(X) depends on m mod 8 (exponents in multiples of pi/4)
print("S_m(X) is 8-periodic in m; |S_m(X)|^2 by m mod 8:",
      [sp.simplify(sp.expand(S(r, X) * sp.conjugate(S(r, X)))) for r in range(8)])
print("S_m(U) is 4-periodic in m; |S_m(U)|^2 by m mod 4:",
      [sp.simplify(sp.Abs(S(r, U)) ** 2) for r in range(4)])

print("=" * 72)
print("C. Energies at a = 1/4: direct real-space sum vs Fourier formula (mpmath)")
mp.mp.dps = 60
aa = mp.mpf(1) / 4
f = lambda r: mp.e ** (-aa * r * r)


def E_direct(Y, nimg=60):
    N = 4
    tot = mp.mpf(0)
    for i in range(N):
        for jj in range(-N * nimg, N * nimg + 1):
            if jj == i:
                continue
            j = jj % N
            n = (jj - j) // N
            xj = mp.mpf(Y[j]) + 4 * n
            tot += (-1) ** i * (-1) ** jj * f(abs(mp.mpf(Y[i]) - xj))
    return -tot / N


def R_fourier(Y, q, M=60):
    tot = mp.mpf(0)
    for k in range(-M, M + 1):
        s = sum((-1) ** j * mp.expj(mp.pi * k * mp.mpf(y) / 2) for j, y in enumerate(Y))
        tot += q ** (k * k) * abs(s) ** 2
    return tot


q = mp.e ** (-mp.pi**2 / (16 * aa))
pref = mp.sqrt(mp.pi / aa) / 16
Xf = [0, mp.mpf(3) / 2, 2, mp.mpf(5) / 2]
EU_d, EX_d = E_direct(U), E_direct(Xf)
EU_f, EX_f = 1 - pref * R_fourier(U, q), 1 - pref * R_fourier(Xf, q)
print("q = exp(-pi^2/4) =", mp.nstr(q, 30))
print("E(U) direct  =", mp.nstr(EU_d, 40))
print("E(U) Fourier =", mp.nstr(EU_f, 40))
print("E(X) direct  =", mp.nstr(EX_d, 40))
print("E(X) Fourier =", mp.nstr(EX_f, 40))
print("paper: E(U)=0.999633292158, E(X)=0.924751872822")
print("|E(U)-0.999633292158| =", mp.nstr(abs(EU_d - mp.mpf('0.999633292158')), 5))
print("|E(X)-0.924751872822| =", mp.nstr(abs(EX_d - mp.mpf('0.924751872822')), 5))
print("E(U)-E(X) =", mp.nstr(EU_d - EX_d, 30), " (README zh: ~0.0748814; Lean README: > 1/36 =", mp.nstr(mp.mpf(1)/36, 10), ")")
print("closed form check E(U) = 1 - 4 sqrt(pi) sum_{k>=0} q^{(4k+2)^2}:",
      mp.nstr(1 - 4 * mp.sqrt(mp.pi) * mp.nsum(lambda k: q ** ((4 * k + 2) ** 2), [0, mp.inf]), 40))
print("R(U) =", mp.nstr(R_fourier(U, q), 25), " R(X) =", mp.nstr(R_fourier(Xf, q), 25), " 4q =", mp.nstr(4 * q, 25))
print("self-term check: with self-term NOT removed, E would be", mp.nstr(-pref * R_fourier(U, q), 20),
      "for U, i.e. differs by exactly f(0)=1")

print("=" * 72)
print("D. Arb-certified enclosures (Fourier series, |m|<=M, rigorous tail)")
ctx.prec = 200
A = arb(1) / 4
qa = (-(arb.pi() ** 2) / (16 * A)).exp()
prefa = (arb.pi() / A).sqrt() / 16
M = 12


def S2_arb(m_, Y):
    # exact squared modulus via real and imaginary parts, Y given as rationals (num, den)
    re = arb(0)
    im = arb(0)
    for j, (nu, de) in enumerate(Y):
        ang = arb.pi() * m_ * arb(nu) / arb(de) / 2
        sg = 1 if j % 2 == 0 else -1
        re += sg * ang.cos()
        im += sg * ang.sin()
    return re * re + im * im


def R_arb(Y):
    tot = arb(0)
    for k in range(-M, M + 1):
        tot += qa ** (k * k) * S2_arb(k, Y)
    # tail: sum_{|k|>M} q^{k^2} |S_k|^2 <= 16 * 2 * sum_{k>M} q^{k^2} <= 32 q^{(M+1)^2}/(1-q)
    tail = 32 * qa ** ((M + 1) ** 2) / (1 - qa)
    return tot + arb(0, tail.upper())


Ua = [(0, 1), (1, 1), (2, 1), (3, 1)]
Xa = [(0, 1), (3, 2), (2, 1), (5, 2)]
EUa = 1 - prefa * R_arb(Ua)
EXa = 1 - prefa * R_arb(Xa)
print("E(U) in", EUa.str(40, radius=True))
print("E(X) in", EXa.str(40, radius=True))
d = EUa - EXa
print("E(U)-E(X) in", d.str(30, radius=True), " certified > 0:", d > 0)
print("paper value 0.999633292158 consistent with ball (|diff|<5e-13):", abs(EUa - arb('0.999633292158')) < arb('5e-13'))
print("paper value 0.924751872822 consistent with ball (|diff|<5e-13):", abs(EXa - arb('0.924751872822')) < arb('5e-13'))

print("=" * 72)
print("E. R(U) bound and the final inequality")
qs = sp.symbols('q', positive=True)
k = sp.symbols('k', integer=True, nonnegative=True)
print("exponent (4k+2)^2 - 4 - 4k = 16k^2+12k >= 0 for k>=0:", sp.expand((4 * k + 2) ** 2 - 4 - 4 * k))
ineq = sp.simplify(sp.together(32 * qs**4 / (1 - qs**4) - 4 * qs))
print("32q^4/(1-q^4) - 4q =", sp.factor(ineq), " (numerator sign = sign of 8q^3+q^4-1 for 0<q<1)")
root = sp.nsolve(8 * qs**3 + qs**4 - 1, qs, 0.49)
print("unique positive root of 8q^3+q^4=1: q* =", root, " => paper's q<=1/4 is conservative")
for qq in [arb(1) / 4]:
    v = 8 * qq**3 + qq**4
    print("8q^3+q^4 at q=1/4 =", v, " <1:", v < 1)
qa4 = arb(1) / 4
print("q(a=1/4) = e^{-pi^2/4} =", qa.str(20), "< 1/4:", qa < qa4)
a_quarter = arb.pi() ** 2 / (16 * (arb(4).log()))
print("q<=1/4  <=>  a <= pi^2/(16 ln 4) =", a_quarter.str(15))

print("=" * 72)
print("F. Species decomposition (zh table), a=1/4, per particle, directed pairs")
mp.mp.dps = 40


def split(Y, nimg=40):
    out = {'AA': mp.mpf(0), 'BB': mp.mpf(0), 'AB': mp.mpf(0)}
    for i in range(4):
        for jj in range(-4 * nimg, 4 * nimg + 1):
            if jj == i:
                continue
            j = jj % 4
            n = (jj - j) // 4
            r = abs(mp.mpf(Y[i]) - (mp.mpf(Y[j]) + 4 * n))
            si, sj = (-1) ** i, (-1) ** jj
            term = -si * sj * f(r) / 4
            key = 'AA' if (i % 2 == 0 and jj % 2 == 0) else ('BB' if (i % 2 == 1 and jj % 2 != 0) else 'AB')
            out[key] += term
    return out


sU, sX = split(U), split(Xf)
for key in ['AA', 'BB', 'AB']:
    print(f"  {key}: U={mp.nstr(sU[key], 12)}  X={mp.nstr(sX[key], 12)}  change={mp.nstr(sX[key]-sU[key], 12)}")
print("  total: U=", mp.nstr(sum(sU.values()), 12), " X=", mp.nstr(sum(sX.values()), 12))
ratio = -(sX['BB'] - sU['BB']) / (sX['AB'] - sU['AB'])
print("  ratio |dBB|/dAB =", mp.nstr(ratio, 10), "(zh says 'about 409 times')")

print("=" * 72)
print("G. eps r^{-2} perturbation (g(r)=r^{-2}); periodic sum sum_n (t+4n)^{-2} = (pi^2/16)/sin^2(pi t/4)")
mp.mp.dps = 40


def E_g(Y):
    N = 4
    tot = mp.mpf(0)
    for i in range(N):
        for j in range(N):
            if i == j:
                tot += 2 * mp.zeta(2) / 16  # sum_{n != 0} (4n)^{-2}
            else:
                dt = mp.mpf(Y[i]) - mp.mpf(Y[j])
                tot += (-1) ** (i + j) * (mp.pi**2 / 16) / mp.sin(mp.pi * dt / 4) ** 2
    return -tot / N


# brute-force check of E_g by direct sum
def E_g_direct(Y, nimg=4000):
    N = 4
    tot = mp.mpf(0)
    for i in range(N):
        for jj in range(-N * nimg, N * nimg + 1):
            if jj == i:
                continue
            j = jj % N
            n = (jj - j) // N
            r = abs(mp.mpf(Y[i]) - (mp.mpf(Y[j]) + 4 * n))
            tot += (-1) ** (i + jj) / r**2
    return -tot / N


mp.mp.dps = 20
gU, gX = E_g(U), E_g(Xf)
print("  E_g(U) closed =", mp.nstr(gU, 15), " direct(truncated) =", mp.nstr(E_g_direct(U, 2000), 10))
print("  E_g(X) closed =", mp.nstr(gX, 15), " direct(truncated) =", mp.nstr(E_g_direct(Xf, 2000), 10))
print("  E_g(U) should equal 2*sum_{m>=1}(-1)^{m+1} m^{-2} = pi^2/6 =", mp.nstr(mp.pi**2 / 6, 15))
mp.mp.dps = 40
dE = EU_d - EX_d
epsstar = dE / (gX - gU)
print("  E_g(X)-E_g(U) =", mp.nstr(gX - gU, 15), " (>0, consistent with Theorem 3 since r^-2 is CM in r)")
print("  strict inequality E_{f+eps g}(X) < E_{f+eps g}(U) holds iff eps <", mp.nstr(epsstar, 15))

print("=" * 72)
print("H. For which a does E_{f_a}(X) < E_{f_a}(U)?  (paper proves it for q<=1/4, i.e. a<=0.44503)")
mp.mp.dps = 30


def diffEa(aval):
    aval = mp.mpf(aval)
    qq = mp.e ** (-mp.pi**2 / (16 * aval))
    pr = mp.sqrt(mp.pi / aval) / 16
    return (1 - pr * R_fourier(Xf, qq, 40)) - (1 - pr * R_fourier(U, qq, 40))


for aval in ['0.05', '0.25', '0.445', '0.5', '0.6', '0.65', '0.7', '0.8', '1', '1.5', '2', '3']:
    print(f"  a={aval:5s}: E(X)-E(U) = {mp.nstr(diffEa(aval), 12)}")
astar = mp.findroot(diffEa, 0.65)
print("  crossing a* (E(X)=E(U)) =", mp.nstr(astar, 20), " q(a*) =", mp.nstr(mp.e ** (-mp.pi**2 / (16 * astar)), 15))

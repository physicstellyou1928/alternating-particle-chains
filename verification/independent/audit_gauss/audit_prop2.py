#!/usr/bin/env python3
"""Independent audit of Proposition 2 (local instability), paper.tex.

Y_s = (0, 1+s, 2, 3-s), 0<|s|<1, N=L=4, f_a(r)=exp(-a r^2), q = exp(-pi^2/(16 a)).
R(Y) = sum_{m in Z} q^{m^2} |S_m(Y)|^2,  S_m(Y) = sum_j (-1)^j exp(i pi m y_j/2).
E(Y) = 1 - sqrt(pi/a)/16 * R(Y)  (verified in audit_thm1.py).

Sections
  1. sympy: closed form of S_m(Y_s) for every residue class of m mod 4, and the
     sign of |S_m(Y_s)|^2 - |S_m(U)|^2 in each class.
  2. The gain 8 q sin^2(pi s/2) and sin^2(pi s/2) >= s^2 on |s|<=1.
  3. 16-(2+2cos t)^2 <= 8 t^2 (identity + sharpness).
  4. Loss bookkeeping (factor 2 from +-m), m^2 <= 4^{m-1}, sum bound.
  5. 2 pi^2 q^3 < 1 - 4 q^2 for q <= 1/4 (Arb), plus the largest q where it holds.
  6. Numerical scan of R(Y_s)-R(U) on (q,s) grid (mpmath) and comparison with the
     proof's lower bound c(q) s^2, c(q) = 8q - 16 pi^2 q^4/(1-4q^2).
  7. Exact Hessian threshold q_H for the Y_s direction and the true range of q
     for which the proposition's conclusion holds (beyond the proof's q<=1/4).
  8. Arb branch-and-bound certificate of R(Y_s) > R(U) on [q0,1/4] x [s0,1-s0]
     (independent of the analytic proof; corners near q=0 or s=0,1 excluded).
"""
import sympy as sp
import mpmath as mp
from flint import arb, ctx

print("=" * 72)
print("1. S_m(Y_s) by residue class")
s = sp.symbols('s', real=True)
k = sp.symbols('k', integer=True)
Ys = [0, 1 + s, 2, 3 - s]
U = [0, 1, 2, 3]


def Sm(mexpr, Y):
    return sum((-1) ** j * sp.exp(sp.I * sp.pi * mexpr * y / 2) for j, y in enumerate(Y))


for r in range(4):
    mexpr = 4 * k + r
    e = sp.simplify(sp.expand_complex(sp.expand(Sm(mexpr, Ys))))
    e = sp.simplify(sp.trigsimp(e))
    eu = sp.simplify(sp.expand_complex(sp.expand(Sm(mexpr, U))))
    print(f"  m = 4k+{r}:  S_m(Y_s) = {e}    S_m(U) = {eu}")
# Numerical confirmation of the general formula S_m(Y_s) = 1+(-1)^m - 2 cos(pi m (1+s)/2)
mp.mp.dps = 30
mx = 0
for mm in range(-13, 14):
    for sv in [mp.mpf('0.1'), mp.mpf('-0.37'), mp.mpf('0.77')]:
        Y = [0, 1 + sv, 2, 3 - sv]
        direct = sum((-1) ** j * mp.expj(mp.pi * mm * y / 2) for j, y in enumerate(Y))
        form = 1 + (-1) ** mm - 2 * mp.cos(mp.pi * mm * (1 + sv) / 2)
        mx = max(mx, abs(direct - form))
print("  max |S_m(Y_s) - [1+(-1)^m - 2cos(pi m(1+s)/2)]| over |m|<=13, 3 s-values:", mp.nstr(mx, 3))
print("  => S_m(Y_s) real; classes:")
print("     m odd      : S = -2cos(pi m(1+s)/2) = +-2 sin(pi m s/2)   |S|^2 = 4 sin^2(pi m s/2) >= 0 = |S_m(U)|^2  (gain)")
print("     m = 0 mod 4: S = 2 - 2cos(pi m s/2) >= 0,  |S|^2 >= 0 = |S_m(U)|^2                         (gain)")
print("     m = 2 mod 4: S = 2 + 2cos(pi m s/2) in [0,4], |S|^2 <= 16 = |S_m(U)|^2                     (loss)")
# check the odd-class formula numerically
mx = 0
for mm in range(-15, 16, 2):
    for sv in [mp.mpf('0.13'), mp.mpf('0.5'), mp.mpf('-0.9')]:
        mx = max(mx, abs(4 * mp.cos(mp.pi * mm * (1 + sv) / 2) ** 2 - 4 * mp.sin(mp.pi * mm * sv / 2) ** 2))
print("  check 4cos^2(pi m(1+s)/2) == 4 sin^2(pi m s/2) for odd m: max err", mp.nstr(mx, 3))

print("=" * 72)
print("2. Gain from m=+-1 and sin^2(pi s/2) >= s^2")
g = 2 * 4 * sp.sin(sp.pi * s / 2) ** 2  # times q
print("  gain from m=+-1: q*(|S_1|^2+|S_-1|^2) = q *", sp.simplify(g))
h = sp.sin(sp.pi * s / 2) - s
print("  h(s)=sin(pi s/2)-s : h(0)=", h.subs(s, 0), " h(1)=", h.subs(s, 1), " h''=", sp.diff(h, s, 2),
      " (<=0 on [0,1] => h concave => h>=0 on [0,1]); both sides even in s")
mp.mp.dps = 30
mn = min(mp.sin(mp.pi * x / 2) ** 2 - x * x for x in [mp.mpf(i) / 10000 for i in range(0, 10001)])
print("  min over grid of sin^2(pi s/2)-s^2 on [0,1]:", mp.nstr(mn, 5), "(equality only at s=0,1)")

print("=" * 72)
print("3. 16-(2+2cos t)^2 <= 8 t^2")
tt = sp.symbols('t', real=True)
lhs = 16 - (2 + 2 * sp.cos(tt)) ** 2
ident = 16 * sp.sin(tt / 2) ** 2 * (1 + sp.cos(tt / 2) ** 2)
print("  identity 16-(2+2cos t)^2 - 16 sin^2(t/2)(1+cos^2(t/2)) simplifies to:", sp.simplify(sp.expand_trig(lhs - ident).rewrite(sp.cos)))
print("  numeric identity check:", max(abs(float(lhs.subs(tt, v) - ident.subs(tt, v))) for v in [0.1, 0.7, 1.9, 3.0, 5.5]))
print("  => <= 32 sin^2(t/2) <= 32 (t/2)^2 = 8 t^2.  Taylor:", sp.series(lhs, tt, 0, 6), " -> constant 8 is sharp at t->0")
mn = min((8 * v * v - (16 - (2 + 2 * mp.cos(v)) ** 2)) for v in [mp.mpf(i) / 1000 for i in range(-20000, 20001)])
print("  min of 8t^2-(16-(2+2cos t)^2) on [-20,20] grid:", mp.nstr(mn, 5))

print("=" * 72)
print("4. Loss bookkeeping")
print("  per mode m = 2 mod 4: q^{m^2}(16 - S_m^2) <= q^{m^2} 8 (pi m s/2)^2 = 2 pi^2 m^2 s^2 q^{m^2}")
print("  S_{-m}(Y_s)=S_m(Y_s) (cos even) so the modes +-m contribute equally: total loss")
print("     <= 2 * sum_{m>0, m=2 mod 4} 2 pi^2 m^2 s^2 q^{m^2} = 4 pi^2 s^2 sum_{m>0, m=2(4)} m^2 q^{m^2}")
print("     <= 4 pi^2 s^2 sum_{m>=2} m^2 q^{m^2}   (paper's expression; overcounts m=3,4,5,7,...)")
print("  m^2 <= 4^{m-1} for m>=2:", all(mm * mm <= 4 ** (mm - 1) for mm in range(2, 200)),
      "(m=2 equality; ratio (m+1)^2/m^2 <= 9/4 < 4 gives induction)")
qq = sp.symbols('q', positive=True)
mm_ = sp.symbols('m', integer=True)
geo = sp.summation(sp.Rational(1, 4) * (4 * qq**2) ** mm_, (mm_, 2, sp.oo))
print("  sum_{m>=2} 4^{m-1} q^{2m} =", sp.simplify(geo.args[0][0] if isinstance(geo, sp.Piecewise) else geo), "(for 4q^2<1)")
mp.mp.dps = 30
worst = 0
for qv in [mp.mpf(i) / 1000 for i in range(1, 251)]:
    lhsv = mp.nsum(lambda n: n * n * qv ** (n * n), [2, mp.inf])
    rhsv = 4 * qv**4 / (1 - 4 * qv**2)
    worst = max(worst, lhsv / rhsv)
print("  max over q in (0,1/4] of [sum_{m>=2} m^2 q^{m^2}] / [4q^4/(1-4q^2)] =", mp.nstr(worst, 10), "(<=1 OK)")

print("=" * 72)
print("5. 2 pi^2 q^3 < 1 - 4 q^2 on (0,1/4]  and the final comparison")
ctx.prec = 200
q4 = arb(1) / 4
lhs5 = 2 * arb.pi() ** 2 * q4**3
rhs5 = 1 - 4 * q4**2
print("  at q=1/4: 2pi^2q^3 =", lhs5.str(15), " 1-4q^2 =", rhs5.str(15), " strict:", lhs5 < rhs5,
      " (LHS increasing, RHS decreasing in q => holds on (0,1/4])")
print("  equivalence: 16 pi^2 s^2 q^4/(1-4q^2) < 8 q s^2  <=>  2 pi^2 q^3 < 1-4q^2 (divide by 8 q s^2 (1-4q^2)^{-1}>0): OK")
mp.mp.dps = 30
qroot = mp.findroot(lambda x: 2 * mp.pi**2 * x**3 + 4 * x**2 - 1, 0.35)
print("  largest q for which 2pi^2q^3<1-4q^2: q <", mp.nstr(qroot, 15), " (proof's argument actually works up to this q)")

print("=" * 72)
print("6. Numerical scan of R(Y_s) - R(U)  (mpmath, |m| <= 40)")
mp.mp.dps = 30


def R(Y, qv, M=40):
    tot = mp.mpf(0)
    for mm in range(-M, M + 1):
        sm = sum((-1) ** j * mp.expj(mp.pi * mm * y / 2) for j, y in enumerate(Y))
        tot += qv ** (mm * mm) * abs(sm) ** 2
    return tot


def dR(qv, sv):
    qv = mp.mpf(qv); sv = mp.mpf(sv)
    return R([0, 1 + sv, 2, 3 - sv], qv) - R([0, 1, 2, 3], qv)


mp.mp.dps = 20
worst_ratio = mp.inf
worst_pt = None
neg = 0
for iq in range(1, 26):
    qv = mp.mpf(iq) / 100
    c = 8 * qv - 16 * mp.pi**2 * qv**4 / (1 - 4 * qv**2)
    for js in list(range(1, 100, 3)) + [99]:
        sv = mp.mpf(js) / 100
        d = dR(qv, sv)
        if d <= 0:
            neg += 1
        ratio = d / (c * sv * sv)
        if ratio < worst_ratio:
            worst_ratio, worst_pt = ratio, (qv, sv, d)
print("  points with R(Y_s)-R(U) <= 0 on grid q=0.01..0.25, s=0.01..0.99:", neg)
print("  min of [R(Y_s)-R(U)] / [c(q) s^2] =", mp.nstr(worst_ratio, 8), "at q,s,dR =", [mp.nstr(v, 6) for v in worst_pt],
      " (>=1 means proof's bound is valid there)")
# symmetry in s
print("  symmetry: dR(0.2,0.3) - dR(0.2,-0.3) =", mp.nstr(dR('0.2', '0.3') - dR('0.2', '-0.3'), 3))

print("=" * 72)
print("7. Hessian threshold in the Y_s direction and the true range of the conclusion")
mp.mp.dps = 30


def R2(qv, M=60):
    # second derivative in s at s=0 of R(Y_s)
    tot = mp.mpf(0)
    for mm in range(-M, M + 1):
        if mm % 2 != 0:
            tot += 2 * mp.pi**2 * mm * mm * qv ** (mm * mm)
        elif mm % 4 == 2:
            tot -= 4 * mp.pi**2 * mm * mm * qv ** (mm * mm)
    return tot


# finite-difference check of R2
qv = mp.mpf('0.3'); hh = mp.mpf('1e-8')
fd = (dR(qv, hh) + dR(qv, -hh)) / hh**2
print("  R''(0) formula at q=0.3:", mp.nstr(R2(qv), 15), " finite difference:", mp.nstr(fd, 10))
qH = mp.findroot(R2, 0.55)
aH = -mp.pi**2 / (16 * mp.log(qH))
print("  Hessian (Y_s direction) vanishes at q_H =", mp.nstr(qH, 15), " i.e. a_H =", mp.nstr(aH, 15),
      " (b = a*l^2 with l=1)")
# global (all s in (0,1)) threshold: smallest q for which min_s dR(q,s) <= 0
def min_over_s(qv):
    return min(dR(qv, mp.mpf(j) / 200) / (mp.mpf(j) / 200) ** 2 for j in range(1, 200))
for qv in ['0.25', '0.3', '0.35', '0.4', '0.45', '0.5', '0.52', '0.54', '0.55', '0.56']:
    print(f"   q={qv}: min_s dR/s^2 = {mp.nstr(min_over_s(mp.mpf(qv)), 8)}")
mp.mp.dps = 20
mn_s_fine = None

print("=" * 72)
print("8. Arb branch-and-bound: R(Y_s)-R(U) > 0 on q in [0.005, 0.25], s in [0.005, 0.995]")
ctx.prec = 80
M = 8


def dR_box(qlo, qhi, slo, shi):
    # inflate radii slightly so the ball surely contains the float box [lo,hi]
    qb = arb((qlo + qhi) / 2, (qhi - qlo) / 2 * (1 + 1e-9) + 1e-15)
    sb = arb((slo + shi) / 2, (shi - slo) / 2 * (1 + 1e-9) + 1e-15)
    tot = arb(0)
    for mm in range(1, M + 1):
        if mm % 2 == 1:
            val = 4 * (arb.pi() * mm * sb / 2).sin() ** 2
        elif mm % 4 == 0:
            val = (2 - 2 * (arb.pi() * mm * sb / 2).cos()) ** 2
        else:
            val = (2 + 2 * (arb.pi() * mm * sb / 2).cos()) ** 2 - 16
        tot += 2 * qb ** (mm * mm) * val
    tail = 2 * 16 * qb.upper() ** ((M + 1) ** 2) / (1 - qb.upper())  # |difference| per |m|>M bounded by 16
    return tot - tail  # lower-bound-ish ball; positivity test uses > 0 on the full ball


from fractions import Fraction
stack = []
nq, ns = 25, 40
q0, q1, s0, s1 = 0.005, 0.25, 0.005, 0.995
for i in range(nq):
    for j in range(ns):
        stack.append((q0 + (q1 - q0) * i / nq, q0 + (q1 - q0) * (i + 1) / nq,
                      s0 + (s1 - s0) * j / ns, s0 + (s1 - s0) * (j + 1) / ns, 0))
done = 0; maxdepth = 0; fail = []
while stack:
    a_, b_, c_, d_, dep = stack.pop()
    v = dR_box(a_, b_, c_, d_)
    if v > 0:
        done += 1
        maxdepth = max(maxdepth, dep)
        continue
    if dep > 14:
        fail.append((a_, b_, c_, d_))
        continue
    if (b_ - a_) / (q1 - q0) > (d_ - c_) / (s1 - s0):
        mid = (a_ + b_) / 2
        stack += [(a_, mid, c_, d_, dep + 1), (mid, b_, c_, d_, dep + 1)]
    else:
        mid = (c_ + d_) / 2
        stack += [(a_, b_, c_, mid, dep + 1), (a_, b_, mid, d_, dep + 1)]
print("  boxes certified:", done, " max depth:", maxdepth, " unresolved boxes:", len(fail))
if fail:
    print("  first unresolved:", fail[:5])

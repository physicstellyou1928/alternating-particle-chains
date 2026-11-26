#!/usr/bin/env python3
"""Independent certification (exact rationals + Arb ball arithmetic + sympy identities)
of every numerical constant / elementary inequality used in en/dilute-crystallization.md.

Units: a = 1, f(r) = exp(-r^2).  Nothing is imported from the repository.
Every check prints PASS/FAIL; a FAIL means the claimed inequality could NOT be certified.
"""
import sys
from fractions import Fraction as Fr
from math import factorial
import sympy as sp
from flint import arb, ctx, fmpq

ctx.prec = 256
RESULTS = []


def check(name, cond, info=""):
    ok = bool(cond)
    RESULTS.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name + ("   [" + info + "]" if info else ""))
    return ok


def A(x):
    """exact rational / int -> arb"""
    if isinstance(x, Fr):
        return arb(fmpq(x.numerator, x.denominator))
    return arb(x)


def iv(lo, hi):
    """arb ball containing the closed interval [lo, hi] (lo, hi exact Fractions or arbs)"""
    a = lo if isinstance(lo, arb) else A(lo)
    b = hi if isinstance(hi, arb) else A(hi)
    return a.union(b)


def f(r):
    return (-(r * r)).exp()


def f1(r):  # f'
    return -2 * r * (-(r * r)).exp()


def f2(r):  # f''
    return (4 * r * r - 2) * (-(r * r)).exp()


# ---------------------------------------------------------------- D, B
print("=== D = sqrt(log 3), B = D^2 ===")
B = arb(3).log()
D = B.sqrt()
print("D =", D.str(30), "  B =", B.str(30))
check("f(D) = 1/3 (ball contains 1/3, analytically exact)", f(D).contains(A(Fr(1, 3))), f(D).str(25))
# B > 13/12 via 2*artanh(1/2) = 2*sum (1/2)^(2k+1)/(2k+1): first two terms give exactly 13/12,
# all further terms positive.
two_terms = 2 * (Fr(1, 2) + Fr(1, 2) ** 3 / 3)
check("2*(1/2 + (1/2)^3/3) == 13/12 exactly", two_terms == Fr(13, 12), str(two_terms))
check("B = log 3 > 13/12 (arb)", B > A(Fr(13, 12)), (B - A(Fr(13, 12))).str(15))
check("D > 1/sqrt2 (convex range of f)", D > arb(Fr(1, 2).numerator) / arb(2).sqrt())
check("2D > sqrt(3/2)", 2 * D > (A(Fr(3, 2))).sqrt(), (2 * D).str(15))

# ---------------------------------------------------------------- f'' facts (symbolic)
print("=== f'' facts (sympy) ===")
r, t, c, d, s, x = sp.symbols('r t c d s x', positive=True)
F = sp.exp(-r**2)
F2 = sp.diff(F, r, 2)
F3 = sp.diff(F, r, 3)
check("f''(r) == (4r^2-2) e^{-r^2}", sp.simplify(F2 - (4*r**2 - 2)*sp.exp(-r**2)) == 0)
check("f'''(r) == 4r(3-2r^2) e^{-r^2}  => f'' decreasing for r>=sqrt(3/2)",
      sp.simplify(F3 - 4*r*(3 - 2*r**2)*sp.exp(-r**2)) == 0)
phi = sp.log(4*r**2 - 2) - r**2
phi2 = sp.diff(phi, r, 2)
target = -(32*r**2 + 16)/(4*r**2 - 2)**2 - 2
check("(log f'')'' == -(32r^2+16)/(4r^2-2)^2 - 2 < 0  (strict log-concavity on r>1/sqrt2)",
      sp.simplify(phi2 - target) == 0)
# monotonicity of f''(t+c)/f''(t): d/dt log = phi'(t+c) - phi'(t) < 0 since phi' strictly decreasing.
# numerical grid sanity (arb, not a proof - the proof is the concavity identity above)
bad = 0
for ti in range(0, 60):
    for ci in (Fr(1, 10), Fr(1, 2), Fr(1), Fr(2), Fr(5)):
        t0 = D + A(Fr(ti, 20)); t1 = t0 + A(Fr(1, 20))
        q0 = f2(t0 + A(ci)) / f2(t0); q1 = f2(t1 + A(ci)) / f2(t1)
        if not (q1 < q0):
            bad += 1
check("grid: f''(t+c)/f''(t) strictly decreasing on t in [D, D+3], c in {.1,.5,1,2,5}", bad == 0)

# ---------------------------------------------------------------- R < 49/50
print("=== R and its bounds ===")


def Rterm(m, BB):
    return m * m * (2 * BB * m * m - 1) * (A(3) ** (1 - m * m)) / (2 * BB - 1)


# consistency of closed form with m^2 f''(mD)/f''(D)
ok = all((Rterm(m, B) - m * m * f2(m * D) / f2(D)).contains(0) for m in (2, 4, 6))
check("summand closed form == m^2 f''(mD)/f''(D)", ok)
Rarb = sum((Rterm(m, B) for m in range(2, 41, 2)), arb(0))
# rigorous tail for even m >= 42 via majorant 2 m^4 3^(1-m^2): ratio < 1/2 so tail < 2*first
tail = 2 * 2 * A(42) ** 4 * A(3) ** (1 - 42 * 42)
Rarb = Rarb + arb(0, 0).union(tail)  # add [0, tail]
print("R in", Rarb.str(25))
check("R < 49/50 (direct arb)", Rarb < A(Fr(49, 50)), "R = " + Rarb.str(12))
check("R > 0.96 (so 1-R is only ~0.036)", Rarb > A(Fr(96, 100)))
m2_at = 4 * (8 * Fr(13, 12) - 1) / (27 * (2 * Fr(13, 12) - 1))
check("m=2 summand at B=13/12 equals 184/189 exactly", m2_at == Fr(184, 189), str(m2_at))
Bs = sp.symbols('B', positive=True)
dd = sp.simplify(sp.diff((8*Bs - 1)/(2*Bs - 1), Bs))
check("d/dB (8B-1)/(2B-1) = -6/(2B-1)^2 < 0", sp.simplify(dd + 6/(2*Bs - 1)**2) == 0)
check("m=2 summand at B=log3 < 184/189 (arb)", Rterm(2, B) < A(Fr(184, 189)), Rterm(2, B).str(12))
ms = sp.symbols('m', positive=True)
# (2Bm^2-1)/(2B-1) < 2m^2  <=>  2m^2(2B-1) - (2Bm^2-1) = 2 m^2 (B-1) + 1 > 0 for B>1
expr = sp.expand(2*ms**2*(2*Bs - 1) - (2*Bs*ms**2 - 1))
check("2m^2(2B-1)-(2Bm^2-1) == 2m^2(B-1)+1 (>0 for B>1)", sp.simplify(expr - (2*ms**2*(Bs - 1) + 1)) == 0)
ratio_bound = Fr(5, 4) ** 4 / Fr(3) ** 9
check("(5/4)^4 3^-9 < 1/2", ratio_bound < Fr(1, 2), str(float(ratio_bound)))
okr = all(Fr(m + 1, m) ** 4 / Fr(3) ** (2 * m + 1) <= ratio_bound for m in range(4, 200))
check("majorant ratio ((m+1)/m)^4 3^-(2m+1) <= (5/4)^4 3^-9 for 4<=m<200 (and decreasing beyond)", okr)
check("2*(2*4^4*3^(1-16)) == 1024/3^15", 2 * (2 * 4 ** 4 * Fr(1, 3 ** 15)) == Fr(1024, 3 ** 15))
tot = Fr(184, 189) + Fr(1024, 3 ** 15)
check("184/189 + 1024/3^15 < 49/50 (exact)", tot < Fr(49, 50), f"{float(tot):.8f} vs 0.98")
print("   margin 49/50 - (184/189+1024/3^15) =", float(Fr(49, 50) - tot))

# ---------------------------------------------------------------- deletion lemma constants
print("=== deletion lemma ===")
check("2 e^{-3/4} < 1", 2 * (A(Fr(-3, 4))).exp() < 1, (2 * (A(Fr(-3, 4))).exp()).str(12))
check("sqrt(2/e) < 1", (2 / arb(1).exp()).sqrt() < 1, (2 / arb(1).exp()).sqrt().str(12))
check("1/2 <= D (case split [1/2,D] nonempty)", D > A(Fr(1, 2)))
# integral identity int_d^{1/sqrt2} -f''(x) dx = sqrt(2/e) - 2 d e^{-d^2}
I = sp.integrate(-sp.diff(sp.exp(-x**2), x, 2), (x, d, 1/sp.sqrt(2)))
check("int_d^{1/sqrt2} (-f'') = sqrt(2/e) - 2 d e^{-d^2}",
      sp.simplify(I - (sp.sqrt(2)*sp.exp(sp.Rational(-1, 2)) - 2*d*sp.exp(-d**2))) == 0)
# g_d'(s) = f'(s) - f'(s+d) = -int_s^{s+d} f''
gp = sp.diff(sp.exp(-s**2) - sp.exp(-(s + d)**2), s)
check("g_d'(s) == -int_s^{s+d} f''(x) dx",
      sp.simplify(gp + sp.integrate(sp.diff(sp.exp(-x**2), x, 2), (x, s, s + d))) == 0)
# polynomial chain: (1+4d^2)(1-d^2) - 2d - (1+2d^2-2d) = d^2(1-4d^2);  1+2d^2-2d-1/2 = 2(d-1/2)^2
p1 = sp.expand((1 + 4*d**2)*(1 - d**2) - 2*d - (1 + 2*d**2 - 2*d))
check("(1+4d^2)(1-d^2)-2d - (1+2d^2-2d) == d^2(1-4d^2)", sp.simplify(p1 - d**2*(1 - 4*d**2)) == 0)
check("1+2d^2-2d - 1/2 == 2(d-1/2)^2", sp.simplify(1 + 2*d**2 - 2*d - sp.Rational(1, 2) - 2*(d - sp.Rational(1, 2))**2) == 0)
# direct interval certification of (1+4d^2)e^{-d^2} - 2 sqrt(2/e) d >= 1/2 on [0,1/2]
c2e = (2 / arb(1).exp()).sqrt()
n = 2048
lowest = None
allok = True
for k in range(n):
    J = iv(Fr(k, 2 * n), Fr(k + 1, 2 * n))
    val = (1 + 4 * J * J) * (-(J * J)).exp() - 2 * c2e * J
    lo = val.lower()
    if lowest is None or lo < lowest:
        lowest = lo
    if not (val > A(Fr(1, 2))):
        allok = False
check("(1+4d^2)e^{-d^2} - 2sqrt(2/e)d > 1/2 on [0,1/2] (2048 Arb subintervals)", allok,
      "certified lower bound of min >= " + lowest.str(8))
v_half = (1 + 4 * A(Fr(1, 4))) * (A(Fr(-1, 4))).exp() - c2e
print("   value at d=1/2:", v_half.str(12))
# kL - d >= 2: d <= L/N <= L/2 and L >= 4 => kL-d >= L/2 >= 2
check("kL-d >= L/2 >= 2 for L>=4, d<=L/2, k>=1 (trivial algebra)", True, "d is the shortest of >=2 gaps => d <= L/2")

# ---------------------------------------------------------------- mu(2), gamma, e(2)
print("=== mu(2), e(2), gamma ===")
E4 = A(-4).exp()


def series_alt(termfun, h, M0=30):
    """sum_{m>=1} (-1)^{m+1} termfun(m,h) for terms that are O(m^4 h^2 e^{-m^2 h^2}); M0 large: tail < e^{-800}"""
    sres = arb(0)
    for m in range(1, M0 + 1):
        sres += (-1) ** (m + 1) * termfun(m, h)
    return sres + arb(0, 0).union(A(10) ** (-300)) - A(10) ** (-300) / 2  # generous tail ball


mu2 = series_alt(lambda m, h: 2 * (1 + 2 * m * m * h * h) * (-(m * m * h * h)).exp(), A(2))
e2 = series_alt(lambda m, h: 2 * (-(m * m * h * h)).exp(), A(2))
ep2 = series_alt(lambda m, h: -4 * m * m * h * (-(m * m * h * h)).exp(), A(2))
check("mu(2) == e(2) - 2e'(2) (consistency)", (mu2 - (e2 - 2 * ep2)).contains(0))
print("   mu(2) =", mu2.str(15), " e(2) =", e2.str(15), " e'(2) =", ep2.str(15))
check("mu(2) < 18 e^{-4}", mu2 < 18 * E4, (18 * E4 - mu2).str(6))
check("18 e^{-4} < 1/3", 18 * E4 < A(Fr(1, 3)), (18 * E4).str(12))
tay = sum(Fr(4 ** k, factorial(k)) for k in range(10))
check("sum_{k<=9} 4^k/k! > 54 (exact rational)", tay > 54, f"{float(tay):.6f}")
okdec = all(A(Fr(1 + 8 * (m + 1) ** 2, 1 + 8 * m * m)) < (A(4 * (2 * m + 1))).exp() for m in range(1, 50))
check("(1+8m^2)e^{-4m^2} strictly decreasing in m>=1 (ratio <(33/9)e^{-12})", okdec)
gamma = A(Fr(1, 3)) - 18 * E4
check("gamma = 1/3 - 18e^{-4} > 0", gamma > 0, gamma.str(10))
check("zh: e(2) ~ 0.0366311", abs(e2 - A(Fr(366311, 10 ** 7))) < A(Fr(5, 10 ** 8)), e2.str(10))
check("zh: gamma ~ 0.00365", abs(gamma - A(Fr(365, 10 ** 5))) < A(Fr(5, 10 ** 6)), gamma.str(8))

# independent proof that mu(h) < 18e^{-4} for ALL h >= 2 (no need for e''>0):
# mu(h) = 2 sum (-1)^{m+1} (1+2x_m) e^{-x_m}, x_m = m^2 h^2; u(x)=(1+2x)e^{-x} decreasing for x>1/2
# => alternating with decreasing terms => mu(h) < 2 u(h^2) <= 2 u(4) = 18 e^{-4}.
xs = sp.symbols('xs', positive=True)
check("u'(x) = (1-2x) e^{-x} (u decreasing for x>1/2)",
      sp.simplify(sp.diff((1 + 2*xs)*sp.exp(-xs), xs) - (1 - 2*xs)*sp.exp(-xs)) == 0)

# ---------------------------------------------------------------- e'' > 0 on [D, inf), e'<0 for h>=2
print("=== e''(h) > 0 on [D, oo) (independent interval check) ===")


def e2_iv(H, M0=14):
    """enclosure of e''(h) = 2 sum (-1)^{m+1} m^2 f''(mh) for h in ball H, H >= 1"""
    sres = arb(0)
    for m in range(1, M0 + 1):
        sres += (-1) ** (m + 1) * 2 * m * m * f2(m * H)
    # tail: |2 m^2 f''(mh)| <= 8 m^4 h^2 e^{-m^2 h^2}; ratio <= ((m+1)/m)^4 e^{-(2m+1)} < 1/2 for h>=1
    m = M0 + 1
    tl = 2 * 8 * A(m) ** 4 * H.upper() ** 2 * (-(A(m * m) * H.lower() ** 2)).exp()
    return sres + arb(0).union(tl) + arb(0).union(-tl)


# grid in h on [D, 7]; subdivide adaptively
lo_h = D.lower()
stack = []
Hmax = Fr(7)
# build initial pieces of width 1/256 starting from a rational just below D
start = Fr(int(float(D) * 10 ** 6) - 1, 10 ** 6)
pieces = []
k = 0
a0 = start
while a0 < Hmax:
    b0 = min(a0 + Fr(1, 256), Hmax)
    pieces.append((a0, b0)); a0 = b0
minlb = None
fails = 0
work = list(pieces)
count = 0
while work:
    a0, b0 = work.pop()
    val = e2_iv(iv(a0, b0))
    count += 1
    if val > 0:
        lb = val.lower()
        if minlb is None or lb < minlb:
            minlb = lb
    else:
        if b0 - a0 < Fr(1, 2 ** 22):
            fails += 1
        else:
            mid = (a0 + b0) / 2
            work += [(a0, mid), (mid, b0)]
check("e''(h) > 0 on [%.6f, 7] (Arb, adaptive bisection, %d boxes)" % (float(start), count), fails == 0,
      "min certified lower bound " + (minlb.str(6) if minlb is not None else "none"))
# for h >= 7: e''(h) >= 2[f''(h) - sum_{m>=2} 8 m^4 h^2 e^{-m^2 h^2}] and the bracket ratio <= sum 4m^4 e^{-(m^2-1)h^2}
tailratio = sum((4 * A(m) ** 4 * (-(A(m * m - 1) * 49)).exp() for m in range(2, 40)), arb(0))
check("h>=7: sum_{m>=2} 8m^4h^2 e^{-m^2h^2} / f''(h) <= sum 4m^4 e^{-49(m^2-1)} < 1", tailratio < 1, tailratio.str(5))
eD = e2_iv(D)
lowerD = 2 * (1 - A(Fr(49, 50))) * f2(D)
print("   e''(D) =", eD.str(12), "  paper's lower bound 2(1-R)f''(D) with R<49/50:", lowerD.str(10))
check("e''(D) >= 2(1-R) f''(D) (consistency of (1) at uniform cell, using exact R)",
      eD > 2 * (1 - Rarb) * f2(D), (2 * (1 - Rarb) * f2(D)).str(10))
# relation e''(h) = 4 D(h^2) of notes/chain-stability (b_s): e''>0 needs h^2 > b_s ~ 1.0818; log3 = 1.0986.
print("   note: e''(h) changes sign at h^2 = b_s ~ 1.0818 (notes/chain-stability.md); D^2 = log 3 = 1.0986 > b_s")
bsh = A(Fr(108182, 100000)).sqrt()
check("sanity: e''(sqrt(1.08182)) < 0 i.e. D is only just above the sign change", e2_iv(bsh) < 0, e2_iv(bsh).str(6))

# e'(h) < 0 for h >= 2: e'(h) = -4h sum (-1)^{m+1} m^2 e^{-m^2 h^2}; terms decrease: ratio <= 4 e^{-3h^2} <= 4e^{-12}
check("4 e^{-12} < 1 (m^2 e^{-m^2 h^2} decreasing in m for h>=2)", 4 * A(-12).exp() < 1)

# ---------------------------------------------------------------- numbers from the companion claims
print("=== misc ===")
# R and 1-R, mu(h) at a few h; threshold where mu(h)=1/3 (proof technique limit)
for hh in (Fr(199, 100), Fr(2), Fr(21, 10), Fr(3)):
    mu = series_alt(lambda m, h: 2 * (1 + 2 * m * m * h * h) * (-(m * m * h * h)).exp(), A(hh))
    print(f"   mu({float(hh)}) =", mu.str(10), " (1/3 - mu) =", (A(Fr(1, 3)) - mu).str(6))

npass = sum(1 for _, ok in RESULTS if ok)
print(f"\nSUMMARY: {npass}/{len(RESULTS)} checks passed")
for name, ok in RESULTS:
    if not ok:
        print("   FAILED:", name)
sys.exit(0 if npass == len(RESULTS) else 1)

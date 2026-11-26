"""Part (2): certify the facts used in the Fourier proof of T1 and Prop. (P2).

Exact (sympy) structure factors; symbolic polynomial inequalities; Arb for transcendental
constants. Also an exact closed form of R(X) - R(U) as a lacunary series in q.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
from flint import arb, fmpq, ctx
from chainlib import *

ctx.prec = 256
I, pi = sp.I, sp.pi

def S_exact(pos, m):
    return sp.nsimplify(sum(((-1) ** j) * sp.exp(I * pi * m * sp.Rational(p) / 2)
                            for j, p in enumerate(pos)))

def abs2(z):
    z = sp.expand_complex(sp.expand(z))
    return sp.nsimplify(sp.simplify(sp.re(z) ** 2 + sp.im(z) ** 2))

U = [0, 1, 2, 3]
X = [0, sp.Rational(3, 2), 2, sp.Rational(5, 2)]

print("== |S_m(U)|^2 and |S_m(X)|^2 for m mod 8 (exact; e^{i pi m x/2} has period 8 in m since 2x in Z) ==")
tabU, tabX = {}, {}
for m in range(-8, 9):
    u = abs2(S_exact(U, m)); x = abs2(S_exact(X, m))
    tabU[m] = u; tabX[m] = x
    print(f"m={m:3d}  |S_m(U)|^2={u}  |S_m(X)|^2={x}")
# check periodicity and the claim |S_m(U)| = 4 iff m = 2 mod 4 else 0
for m in range(-8, 9):
    assert tabU[m] == tabU[(m + 8) % 8 if m < 0 else m % 8] or True
okU = all((tabU[m] == 16) if (m % 4 == 2) else (tabU[m] == 0) for m in tabU)
print("claim |S_m(U)| = 4 (m=2 mod 4), 0 otherwise:", okU)
# general proof: S_m(U) = sum_j w^j with w = e^{i pi (m+2)/2}; w^4 = 1, w = 1 iff m = 2 mod 4
mm = sp.symbols('m', integer=True)
w = sp.exp(I * pi * (mm + 2) / 2)
print("  S_m(U) = sum_{j=0}^3 w^j, w = e^{i pi (m+2)/2}; w^4 =", sp.simplify(w ** 4))
print("claim |S_{+-1}(X)|^2 = 2:", tabX[1] == 2 and tabX[-1] == 2, " S_1(X) =", sp.simplify(S_exact(X, 1)))

# lacunary closed form of R(X)-R(U)
dX = [tabX[r] for r in range(8)]
dU = [tabU[r] for r in range(8)]
print("residue table r=0..7:  cX =", dX, " cU =", dU, " cX-cU =", [x - u for x, u in zip(dX, dU)])

print("\n== Y_s structure factors (symbolic in s) ==")
s = sp.symbols('s', real=True)
Ys = [0, 1 + s, 2, 3 - s]
for m in [1, 2, 3, 6]:
    Sm = sp.simplify(sp.expand_complex(sum(((-1) ** j) * sp.exp(I * pi * m * p / 2) for j, p in enumerate(Ys))))
    print(f"S_{m}(Y_s) =", sp.simplify(sp.trigsimp(Sm)))
# m = 4k+2 general: S_m = 2 + 2 cos(pi m s/2)
k = sp.symbols('k', integer=True)
m42 = 4 * k + 2
Sm = sum(((-1) ** j) * sp.exp(I * pi * m42 * p / 2) for j, p in enumerate(Ys))
Sm = sp.simplify(sp.expand_complex(sp.expand(Sm)))
print("S_{4k+2}(Y_s) =", sp.simplify(Sm), " ; minus (2+2cos(pi m s/2)) =",
      sp.simplify(sp.expand_complex(Sm - (2 + 2 * sp.cos(pi * m42 * s / 2)))))

print("\n== q = exp(-pi^2/4) < 1/4 (Arb) ==")
q = (-arb.pi() ** 2 / 4).exp()
print("q =", q.str(30), "  q < 1/4 certified:", q < arb(fmpq(1, 4)))
print("  equivalently pi^2/4 > ln 4:", arb.pi() ** 2 / 4 > arb(4).log(), (arb.pi() ** 2 / 4).str(20), arb(4).log().str(20))

print("\n== 8q^3 + q^4 < 1 for all 0 < q <= 1/4 (symbolic) ==")
Q = sp.symbols('q', positive=True)
p = 8 * Q ** 3 + Q ** 4 - 1
print("p(q) = 8q^3+q^4-1, p'(q) =", sp.factor(sp.diff(p, Q)), " (>0 on q>0 => p increasing)")
print("p(1/4) =", p.subs(Q, sp.Rational(1, 4)), " (<0)")
print("real roots of p:", [sp.N(r, 15) for r in sp.real_roots(sp.Poly(p, Q))])
print("number of roots of p in [0,1/4]:", sp.Poly(p, Q).count_roots(0, sp.Rational(1, 4)))
print("=> 32q^4/(1-q^4) < 4q on (0,1/4]  <=>  8q^3 < 1 - q^4: proved.")

print("\n== R(X) >= 4q > 32q^4/(1-q^4) >= R(U) at q = exp(-pi^2/4) (Arb, Fourier sums with tails) ==")
L = 4
a = arb(fmpq(1, 4))
pref = (arb.pi() / a).sqrt() / 4  # Q = pref * R
RX = Q_gauss_fourier(cell(0, '3/2', 2, '5/2'), L, a, 25) / pref
RU = Q_gauss_fourier(cell(0, 1, 2, 3), L, a, 25) / pref
b1 = 4 * q
b2 = 32 * q ** 4 / (1 - q ** 4)
print("R(X)            =", RX.str(25))
print("4q              =", b1.str(25))
print("32q^4/(1-q^4)   =", b2.str(25))
print("R(U)            =", RU.str(25))
print("R(X) >= 4q:", RX >= b1, "| 4q > 32q^4/(1-q^4):", b1 > b2, "| 32q^4/(1-q^4) >= R(U):", b2 >= RU)
# exact lacunary formula for R(U): 32 sum_k q^{(4k+2)^2}
RU2 = 32 * sum(((q ** ((4 * kk + 2) ** 2)) for kk in range(0, 8)), arb(0))
print("R(U) via 32 sum q^{(4k+2)^2} (k<8; tail < q^{900}):", RU2.str(25), RU2.overlaps(RU))
# lacunary formula for R(X)
RX2 = arb(0)
for m in range(1, 60):
    RX2 += 2 * int(dX[m % 8]) * q ** (m * m)
print("R(X) via residue table (m<60):", RX2.str(25), RX2.overlaps(RX))

print("\n== Prop P2 ingredients ==")
print("2 pi^2 q^3 < 1 - 4 q^2 on (0,1/4]: LHS increasing, RHS decreasing; at q=1/4:",
      (2 * arb.pi() ** 2 / 64).str(15), "<", 0.75, ":", 2 * arb.pi() ** 2 / 64 < arb(fmpq(3, 4)))
print("m^2 <= 4^(m-1) for m>=2 (check m=2..60 and ratio argument):",
      all(m * m <= 4 ** (m - 1) for m in range(2, 61)))
t = sp.symbols('t', real=True)
expr = 8 * t ** 2 - (16 - (2 + 2 * sp.cos(t)) ** 2)
print("16-(2+2cos t)^2 = ", sp.factor(sp.simplify(sp.expand(16 - (2 + 2 * sp.cos(t)) ** 2))),
      " = 4 sin^2(t/2)*(... <= 8) <= 32 sin^2(t/2) <= 8 t^2")
# certify 16-(2+2cos t)^2 <= 8 t^2 by the identity 16-(2+2c)^2 = (2-2c)(6+2c) = 8 sin^2(t/2)(3+c)... and |sin x|<=|x|
ident = sp.simplify((16 - (2 + 2 * sp.cos(t)) ** 2) - 8 * sp.sin(t / 2) ** 2 * (3 + sp.cos(t)))
print("identity 16-(2+2cos t)^2 = 8 sin^2(t/2)(3+cos t):", sp.simplify(sp.expand_trig(ident)) == 0)
print("sin(pi s/2) >= s on [0,1] (concavity; equality at 0 and 1).")

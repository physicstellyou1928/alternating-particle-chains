#!/usr/bin/env python3
"""Independent Arb (ball arithmetic) cross-check of the quantities that the Lean
formalization talks about.  Written from the mathematical definitions, not from
the repo's scripts.

(T1)  E(x) = -(1/4) sum_{i=0}^{3} sum_{J in Z, J != i} s_i s_J f(|x_i - x_J|),
      s_J = (-1)^J, x_{j+4m} = x_j + 4m, f(r) = exp(-r^2/4).

Also re-derives:
  * the Lean shell coefficients pairShell/expectedUniform/expectedShifted by brute
    force enumeration of labelled pairs on the half-integer grid,
  * the Lean real-space shell series sum_n c(n) q^{n^2}, q = exp(-1/16),
  * the Lean Fourier representation spatialEnergy(t) = 1 - (sqrt(pi)/2) M(pi t/2, e^{-pi^2/4})/4,
  * every rational inequality used in ArithmeticBounds.lean / GaussianFourier.lean.
"""
from fractions import Fraction as Fr
from flint import arb, ctx

ctx.prec = 200

def f(r):
    return (-(r * r) / 4).exp()

def sgn(J):
    return 1 if J % 2 == 0 else -1

def pos(x, J):
    j, m = J % 4, J // 4          # python floor-div / mod: J = j + 4m, 0<=j<4
    return x[j] + 4 * m

def energy_T1(x, K=12):
    """direct literal sum over |J| <= 4K+3 with rigorous tail enclosure"""
    tot = arb(0)
    for i in range(4):
        for J in range(-4 * K, 4 * K + 4):
            if J == i:
                continue
            tot += sgn(i) * sgn(J) * f(abs(pos(x, i) - pos(x, J)))
    # tail: for |m| > K, |x_i - x_j - 4m| >= 4|m| - 4 (positions in [0,4)), each of
    # 16 (i,j) pairs and both directions: <= 2*16*sum_{m>K} exp(-(4m-4)^2/4)
    tail = arb(0)
    for m in range(K + 1, K + 60):
        tail += (-(arb(4 * m - 4) ** 2) / 4).exp()
    tail = 2 * 16 * tail * 2  # generous factor 2 for the m>K+60 remainder
    return -tot / 4 + arb(0, tail.upper())

U = [arb(0), arb(1), arb(2), arb(3)]
X = [arb(0), arb(3) / 2, arb(2), arb(5) / 2]
EU = energy_T1(U)
EX = energy_T1(X)
print("E(U) =", EU.str(20, radius=True))
print("E(X) =", EX.str(20, radius=True))
print("E(U)-E(X) =", (EU - EX).str(20, radius=True))
print("claimed E(U)=0.999633292158, E(X)=0.924751872822")
print("  |E(U)-claim| <", abs(EU - arb("0.999633292158")).upper())
print("  |E(X)-claim| <", abs(EX - arb("0.924751872822")).upper())
print("certified E(X) < E(U):", bool(EX < EU))
print("certified E(U)-E(X) > 1/36:", bool(EU - EX > arb(1) / 36))
print("certified E(U)-E(X) > 1/20:", bool(EU - EX > arb(1) / 20), " (true but NOT what Lean proves)")
print("certified E(U)-E(X) < 1/10:", bool(EU - EX < arb(1) / 10), " (so 'gap > 1/10' is FALSE -> negative test)")

# ---------------- Lean half-grid shell coefficients ---------------------------
uniform_h = [0, 2, 4, 6]
shifted_h = [0, 3, 4, 5]
sign4 = [1, -1, 1, -1]

def pairShell(p, k):
    """Lean: sum_i sum_j [step(p i,k)=p j] s_i s_j + [step(p j,k)=p i] s_i s_j"""
    tot = 0
    for i in range(4):
        for j in range(4):
            if (p[i] + k) % 8 == p[j]:
                tot += sign4[i] * sign4[j]
            if (p[j] + k) % 8 == p[i]:
                tot += sign4[i] * sign4[j]
    return tot

def brute_shell(p, n):
    """my own count: signed number of ordered (i, image J) pairs at half-grid distance n>0
    (both directions), from explicit image positions"""
    tot = 0
    for i in range(4):
        for j in range(4):
            for m in range(-5, 6):
                d = p[j] + 8 * m - p[i]
                if abs(d) == n:
                    tot += sign4[i] * sign4[j]
    return tot

expU = {0: 8, 2: -8, 4: 8, 6: -8}
expX = {0: 8, 1: -4, 2: 2, 3: -4, 4: 4, 5: -4, 6: 2, 7: -4}
okU = all(pairShell(uniform_h, k) == expU.get(k, 0) for k in range(8))
okX = all(pairShell(shifted_h, k) == expX.get(k, 0) for k in range(8))
okB = all(brute_shell(uniform_h, n) == pairShell(uniform_h, n % 8) and
          brute_shell(shifted_h, n) == pairShell(shifted_h, n % 8) for n in range(1, 30))
print("pairShell == expectedUniform:", okU, " expectedShifted:", okX,
      " brute image count == pairShell(n mod 8) for n=1..29:", okB)
shellCoeff = [expX.get(k, 0) - expU.get(k, 0) for k in range(8)]
print("shellCoeff (X - U) =", shellCoeff, " Lean: [0,-4,10,-4,-4,-4,10,-4]")

q = (arb(-1) / 16).exp()
def shell_energy(p, N=200):
    s = arb(0)
    for n in range(1, N):
        s += pairShell(p, n % 8) * q ** (n * n)
    return -s / 4
print("Lean `energy uniform weight` =", shell_energy(uniform_h).str(20), " (should equal E(U))")
print("Lean `energy shifted weight` =", shell_energy(shifted_h).str(20), " (should equal E(X))")
S = sum((shellCoeff[n % 8] * q ** (n * n) for n in range(1, 200)), arb(0))
print("sum_n shellCoeff q^{n^2} =", S.str(20), " Lean proves > 1/9 =", (arb(1) / 9).str(10))

# ---------------- Fourier side --------------------------------------------------
import math
qF = (-(arb.pi() ** 2) / 4).exp()
def weightF(theta, m):
    v = 1 + (m * arb.pi()).cos() - 2 * (m * theta).cos()
    return v * v   # (not v**2: arb ** on a ball containing 0 goes through log -> nan)
def fourierMass(theta, qq, N=40):
    return 2 * sum((weightF(theta, n) * qq ** (n * n) for n in range(1, N)), arb(0))
def spatialEnergy(t):
    return 1 - arb.pi().sqrt() / 2 * fourierMass(arb.pi() * t / 2, qF) / 4
print("Fourier spatialEnergy(1)   =", spatialEnergy(arb(1)).str(20))
print("Fourier spatialEnergy(1/2) =", spatialEnergy(arb(1) / 2).str(20))
print("  |spatialEnergy(1)-E(U)| <", abs(spatialEnergy(arb(1)) - EU).upper(),
      " |spatialEnergy(1/2)-E(X)| <", abs(spatialEnergy(arb(1) / 2) - EX).upper())
print("first modes: weight(pi/2,1) =", weightF(arb.pi()/2, 1).str(5), " weight(pi/4,1) =", weightF(arb.pi()/4, 1).str(10))
print("q_F = exp(-pi^2/4) =", qF.str(15), "<= 1/4:", bool(qF <= arb(1) / 4))

# ---------------- rational inequalities of ArithmeticBounds.lean --------------
a, b = Fr(480, 512), Fr(481, 512)
w = (arb(-1) / 16).exp()
print("480/512 <= e^{-1/16} <= 481/512:", bool(arb(a.numerator) / a.denominator <= w),
      bool(w <= arb(b.numerator) / b.denominator), " e^{-1/16} =", w.str(12))
hp = 5 * (a**4 + a**36) - 2 * (b + b**9 + b**16 + b**25 + b**49)
print("5(a^4+a^36)-2(b+b^9+b^16+b^25+b^49) =", float(hp), "> 1/12:", hp > Fr(1, 12))
print("(481/512)^81 < 1/144:", b**81 < Fr(1, 144), float(b**81))
print("(481/512)^19 < 1/2:", b**19 < Fr(1, 2), float(b**19))
# headPoly at the true weight, and the Lean head identity sum_{n<8} term = 2 headPoly
head = sum((shellCoeff[(n + 1) % 8] * w ** ((n + 1) ** 2) for n in range(8)), arb(0))
hpw = 5 * (w**4 + w**36) - 2 * (w + w**9 + w**16 + w**25 + w**49)
print("head 8 terms =", head.str(15), " 2*headPoly(w) =", (2 * hpw).str(15))
# tail minorant used in Direct.lean: (n+9)^2 >= 81+19n
print("(n+9)^2 >= 81+19n for n<10^5:", all((n + 9) ** 2 >= 81 + 19 * n for n in range(10**5)))

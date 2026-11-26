"""Part (4):
 (a) repeated 4-site cells (N = 8, 12, ..., L = N) give the same energy per particle (Arb, direct+Fourier);
 (b) f = exp(-r^2/4) + eps r^{-2}: certify the largest eps for which E(X) < E(U), via two closed forms
     of the r^{-2} lattice sums (csc^2 and Hurwitz zeta) and a crude direct partial sum;
     also sup over the Y_s family of the admissible eps (float + Arb at the optimum);
 (c) extra: N=4 local-instability threshold along Y_s (second derivative at s=0), compared with
     the Hessian symbol of notes/chain-stability.md evaluated at k = pi/2, and with P2's q<=1/4.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, fmpq, ctx
from chainlib import *

ctx.prec = 256
PI = arb.pi()
a = arb(fmpq(1, 4))
U4 = cell(0, 1, 2, 3)
X4 = cell(0, '3/2', 2, '5/2')

print("== (a) repeated cells ==")
EU4 = energy_gauss_fourier(U4, 4, a, 30)
EX4 = energy_gauss_fourier(X4, 4, a, 30)
print("N=4 : E(U) =", EU4.str(30), " E(X) =", EX4.str(30))
for k in (2, 3, 4, 5, 10):
    N = 4 * k
    Uk = [x + 4 * r for r in range(k) for x in U4]
    Xk = [x + 4 * r for r in range(k) for x in X4]
    EUd = energy_gauss_direct(Uk, N, a, 4)
    EXd = energy_gauss_direct(Xk, N, a, 4)
    EUf = energy_gauss_fourier(Uk, N, a, 30 * k)
    EXf = energy_gauss_fourier(Xk, N, a, 30 * k)
    print(f"N={N:3d}: E(U) dir {EUd.str(25)} four {EUf.str(25)} | E(X) dir {EXd.str(25)} four {EXf.str(25)}")
    print(f"        overlaps with N=4 values: U {EUd.overlaps(EU4) and EUf.overlaps(EU4)}, "
          f"X {EXd.overlaps(EX4) and EXf.overlaps(EX4)};  |E_N(X)-E_4(X)| <= {float(abs(EXd-EX4).upper()):.1e}")
# Fourier remark: for the k-fold cell S_m vanishes unless k | m, and S_{k m'}(tiled) = k S_{m'}(cell), giving the identity exactly.

print("\n== (b) eps r^{-2} perturbation ==")
E2U_c = energy_inv2_closed(U4, 4); E2X_c = energy_inv2_closed(X4, 4)
E2U_h = energy_inv2_hurwitz(U4, 4); E2X_h = energy_inv2_hurwitz(X4, 4)
print("E_{r^-2}(U) csc^2   =", E2U_c.str(30), "   Hurwitz =", E2U_h.str(30), " overlap:", E2U_c.overlaps(E2U_h))
print("pi^2/6              =", (PI ** 2 / 6).str(30), " overlap:", E2U_c.overlaps(PI ** 2 / 6))
print("E_{r^-2}(X) csc^2   =", E2X_c.str(30), "   Hurwitz =", E2X_h.str(30), " overlap:", E2X_c.overlaps(E2X_h))
# crude direct partial sum with tail bound sum_{n>=M} 1/(nL)^2 <= (1/M + 1/M^2)/L^2 per (i,j0,side)
def inv2_direct(xs, L, M):
    N = len(xs); s = signs(N); tot = arb(0)
    for i in range(N):
        for j0 in range(N):
            acc = arb(0)
            for kk in range(-M, M + 1):
                if i == j0 and kk == 0:
                    continue
                dd = arb(xs[i] - xs[j0] - kk * L)
                acc += 1 / (dd * dd)
            tot += s[i] * s[j0] * acc
    tail = arb(2 * N) * (arb(1) / M + arb(1) / (M * M)) / (L * L)
    return ball_err(-tot / N, tail)
ctx.prec = 80
E2U_d = inv2_direct(U4, 4, 3000); E2X_d = inv2_direct(X4, 4, 3000)
ctx.prec = 256
print("direct partial sums (M=3000, crude rigorous tail): U", E2U_d.str(8), " X", E2X_d.str(8),
      " consistent:", E2U_d.overlaps(E2U_c) and E2X_d.overlaps(E2X_c))
dG = EU4 - EX4
d2 = E2X_c - E2U_c
epsmax = dG / d2
print("E_G(U)-E_G(X)       =", dG.str(25))
print("E_2(X)-E_2(U)       =", d2.str(25), " (>0, consistent with T3: U is optimal for r^-2)")
print("eps_max (X beats U iff eps < eps_max) =", epsmax.str(25))
for e in (fmpq(1, 100), fmpq(1, 10), fmpq(1, 2)):
    Dm = (EX4 + e * E2X_c) - (EU4 + e * E2U_c)
    print(f"   eps={e}: E(X)-E(U) = {Dm.str(15)}")

# sup over Y_s of the admissible eps:  eps_Y(s) = (E_G(U)-E_G(Y_s)) / (E_2(Y_s)-E_2(U))
def EG(s):  # float closed form at a=1/4 via Fourier, using chainlib (arb)
    Ys = [fmpq(0), 1 + s, fmpq(2), 3 - s]
    return energy_gauss_fourier(Ys, 4, a, 25), energy_inv2_closed(Ys, 4)
best = None
for kk in range(1, 1000):
    sv = fmpq(kk, 1000)
    g, h = EG(sv)
    e = (EU4 - g) / (h - E2U_c)
    if best is None or float(e.mid()) > float(best[1].mid()):
        best = (sv, e)
# refine around best
lo = best[0] - fmpq(1, 1000); hi = best[0] + fmpq(1, 1000)
for kk in range(0, 201):
    sv = lo + (hi - lo) * fmpq(kk, 200)
    g, h = EG(sv)
    e = (EU4 - g) / (h - E2U_c)
    if float(e.mid()) > float(best[1].mid()):
        best = (sv, e)
print(f"sup over Y_s (grid 1e-5) of admissible eps ~ {best[1].str(12)} at s ~ {float(best[0].p)/float(best[0].q):.5f}"
      f"  (so some Y_s beats U for every eps < this; X=Y_1/2 alone gives {epsmax.str(8)})")

print("\n== (c) N=4 local instability along Y_s at s=0 ==")
# R(Y_s)-R(U) = 2 pi^2 s^2 [ sum_{m odd>0} m^2 q^{m^2} - 2 sum_{m=2 mod 4, >0} m^2 q^{m^2} ] + O(s^4)
def G(qb, M=60):
    t = arb(0)
    for m in range(1, M):
        if m % 2 == 1:
            t += m * m * ipow(qb, m * m)
        elif m % 4 == 2:
            t -= 2 * m * m * ipow(qb, m * m)
    return t
lo, hi = arb(fmpq(40, 100)), arb(fmpq(60, 100))
print("G(0.40) =", G(lo).str(10), " G(0.60) =", G(hi).str(10))
for _ in range(120):
    mid = (lo + hi) / 2
    gm = G(mid)
    if gm > 0: lo = mid
    elif gm < 0: hi = mid
    else: break
qs = lo.union(hi)
a_s = PI ** 2 / (16 * (-qs.log()))
print("q_s =", qs.str(20), "  a_s = b_s(N=4, Y_s mode) =", a_s.str(20))
# cross-check with the repo note's symbol Lambda_b(k) = sum_m A_m(b)(1-cos mk), A_m=(-1)^{m+1}(2bm^2-1)e^{-bm^2}, k=pi/2, h=1
def Lam(b, k=PI / 2, M=60):
    t = arb(0)
    for m in range(1, M):
        Am = (-1) ** (m + 1) * (2 * b * m * m - 1) * (-b * m * m).exp()
        t += Am * (1 - (m * k).cos())
    return t
print("Lambda_b(pi/2) at b=a_s:", Lam(a_s).str(10), "; at a_s-1e-6:", Lam(a_s - arb('1e-6')).str(5),
      "; at a_s+1e-6:", Lam(a_s + arb('1e-6')).str(5))

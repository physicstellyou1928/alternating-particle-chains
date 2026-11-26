"""Part (4b): for f = exp(-r^2/4) + eps r^{-2}, N=L=4, the largest eps for which SOME Y_s beats U.
eps_Y(s) = (E_G(U)-E_G(Y_s)) / (E_2(Y_s)-E_2(U)); its s->0 limit is the ratio of second derivatives:
  E_G(U)-E_G(Y_s) = c_G s^2 + O(s^4),  c_G = (sqrt(pi/a)/16) * 2 pi^2 * G(q),
     G(q) = sum_{m odd>0} m^2 q^{m^2} - 2 sum_{m=2 mod 4, m>0} m^2 q^{m^2}
  E_2(Y_s)-E_2(U) = c_2 s^2 + O(s^4)  (exact symbolic series of the csc^2 closed form).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
from flint import arb, fmpq, ctx
from chainlib import *

ctx.prec = 256
s = sp.symbols('s')
pos = [0, 1 + s, 2, 3 - s]
sg = [1, -1, 1, -1]
E2 = sp.pi ** 2 / 12
for i in range(4):
    for j in range(4):
        if i != j:
            E2 += sg[i] * sg[j] * (sp.pi / 4) ** 2 / sp.sin(sp.pi * (pos[i] - pos[j]) / 4) ** 2
E2 = -E2 / 4
ser = sp.series(E2, s, 0, 5).removeO()
ser = sp.expand(sp.nsimplify(sp.simplify(sp.expand(ser))))
print("E_2(Y_s) series:", sp.simplify(ser))
c0 = sp.simplify(ser.coeff(s, 0)); c2 = sp.simplify(ser.coeff(s, 2)); c1 = sp.simplify(ser.coeff(s, 1))
print("E_2(U) =", c0, "(pi^2/6?)", sp.simplify(c0 - sp.pi ** 2 / 6) == 0, "; linear coeff =", c1, "; c_2 =", c2, "=", sp.N(c2, 25))

PI = arb.pi()
a = arb(fmpq(1, 4))
q = (-PI ** 2 / (16 * a)).exp()
G = arb(0)
for m in range(1, 40):
    if m % 2 == 1:
        G += m * m * q ** (m * m)
    elif m % 4 == 2:
        G -= 2 * m * m * q ** (m * m)
cG = (PI / a).sqrt() / 16 * 2 * PI ** 2 * G
c2a = arb(str(sp.N(c2, 80)))
print("c_G =", cG.str(25), "  c_2 =", c2a.str(25))
eps0 = cG / c2a
print("eps_0 = lim_{s->0} eps_Y(s) = c_G/c_2 =", eps0.str(25))
# confirm with exact Arb evaluation at small s and monotone decrease of eps_Y(s)
EU = energy_gauss_fourier(cell(0, 1, 2, 3), 4, a, 25); E2U = energy_inv2_closed(cell(0, 1, 2, 3), 4)
prev = None; mono = True
vals = []
for kk in [1, 10, 100] + list(range(1000, 1000000, 1000)):
    sv = fmpq(kk, 10 ** 6)
    Ys = [fmpq(0), 1 + sv, fmpq(2), 3 - sv]
    num = -diff_gauss_fourier(Ys, cell(0, 1, 2, 3), 4, a, 25)
    den = energy_inv2_closed(Ys, 4) - E2U
    e = num / den
    vals.append((kk, e))
    if prev is not None and not (e < prev):
        mono = False
    prev = e
for kk, e in vals[:4] + vals[-2:]:
    print(f"   eps_Y(s={kk}/1e6) = {e.str(20)}")
print("eps_Y(s) certified strictly decreasing along the grid s = 1e-6,1e-5,1e-4,1e-3,2e-3,...,0.999:", mono)

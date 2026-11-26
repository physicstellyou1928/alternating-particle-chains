"""Part (1): certify T1 with Arb, two independent ways.
N = L = 4, f(r) = exp(-r^2/4) (a = 1/4), U = (0,1,2,3), X = (0,3/2,2,5/2)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, fmpq, ctx
from chainlib import *

ctx.prec = 320
a = arb(fmpq(1, 4))
L = 4
U = cell(0, 1, 2, 3)
X = cell(0, '3/2', 2, '5/2')

def show(name, x, d=32):
    print(f"{name:28s} = {x.str(d)}   (rad ~ {float(x.rad()):.2e})")

res = {}
for M in (6, 12, 20):
    EU = energy_gauss_direct(U, L, a, M)
    EX = energy_gauss_direct(X, L, a, M)
    print(f"[direct] M={M}: tail bound on E = {float(gauss_tail_direct(a, L, M, 4)):.3e}")
    show("  E(U) direct", EU); show("  E(X) direct", EX)
    res[('D', M)] = (EU, EX)
for Mf in (6, 12, 20):
    EU = energy_gauss_fourier(U, L, a, Mf)
    EX = energy_gauss_fourier(X, L, a, Mf)
    print(f"[fourier] Mf={Mf}: tail bound on E = {float(gauss_tail_fourier(a, L, Mf, 4)/4):.3e}")
    show("  E(U) fourier", EU); show("  E(X) fourier", EX)
    res[('F', Mf)] = (EU, EX)

EUd, EXd = res[('D', 20)]
EUf, EXf = res[('F', 20)]
print()
print("overlap E(U) direct/fourier:", EUd.overlaps(EUf))
print("overlap E(X) direct/fourier:", EXd.overlaps(EXf))
EU = EUd.intersection(EUf)
EX = EXd.intersection(EXf)
D = EU - EX
Dd = EUd - EXd
Df = EUf - EXf
Df2 = diff_gauss_fourier(X, U, L, a, 20)  # E(X)-E(U) single-sum
show("E(U) (intersection)", EU, 40)
show("E(X) (intersection)", EX, 40)
show("E(U)-E(X) direct", Dd, 40)
show("E(U)-E(X) fourier", Df, 40)
show("E(U)-E(X) single-sum", -Df2, 40)
print("E(U)-E(X) > 0 certified (direct)  :", Dd > 0)
print("E(U)-E(X) > 0 certified (fourier) :", Df > 0)
print("E(U)-E(X) > 1/36 certified        :", Dd > arb(fmpq(1, 36)), Df > arb(fmpq(1, 36)))
print("margin over 1/36:", (D - arb(fmpq(1, 36))).str(20))
print()
claims = {"E(U)": (EU, "0.999633292158"), "E(X)": (EX, "0.924751872822"),
          "E(U)-E(X)": (D, "0.074881419336")}
for k, (v, c) in claims.items():
    cc = arb(c)
    err = v - cc
    print(f"{k:10s} certified {v.str(30)}  claimed {c}  |diff| <= {float(abs(err).upper()):.3e}  "
          f"(within 0.5e-12: {abs(err) < arb('5e-13')})")
# a few more numbers useful for the report
q = (-arb.pi() ** 2 / 4).exp()
show("q = exp(-pi^2/4)", q)
pref = (arb.pi() / a).sqrt() / 16
show("sqrt(pi/a)/16", pref)
RU = (1 - EU) / pref
RX = (1 - EX) / pref
show("R(U)", RU); show("R(X)", RX)

"""Part (3): scale family f_a(r) = exp(-a r^2), N = L = 4.

(A) D(a) := E_a(X) - E_a(U) on a grid a in (0,3] -- Arb, both direct and Fourier, overlap checked.
(B) Fully rigorous sign analysis on all of a in (0,3] via the exact lacunary representation
      R(X) - R(U) = 2 q H(q),   H(q) = sum_{m>=1} d_{m mod 8} q^{m^2-1},  d = [0,2,-12,2,16,2,-12,2]
    (table proven exactly in part2), q = exp(-pi^2/(16 a)) increasing in a, D(a) = -(sqrt(pi/a)/16) 2 q H(q).
    Adaptive interval bisection in q over (0, q(3)], plus certified H' < 0 on the root bracket
    (=> unique root q*, unique critical a*).
(C) Y_s family at a = 1/4 and a = a_c = pi^2/(16 ln 4) (q = 1/4 exactly): certify E(Y_s) < E(U)
    for 51 values of s, by direct sum and by Fourier.
(D) Optimal s at a = 1/4 (float scan + scipy), and the infimum over the family.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, fmpq, ctx
from chainlib import *
import numpy as np

ctx.prec = 200
L = 4
U = cell(0, 1, 2, 3)
X = cell(0, '3/2', 2, '5/2')
PI = arb.pi()

def M_direct(a_float):
    # tail exp(-16 a M^2) <= 2^-220
    return max(2, int(math.ceil(math.sqrt(160.0 / (16 * a_float)))) + 1)

def M_fourier(a_float):
    # tail q^{(M+1)^2}, ln q = -pi^2/(16a): need pi^2 (M+1)^2/(16 a) >= 160
    return max(2, int(math.ceil(math.sqrt(160.0 * 16 * a_float) / math.pi)) + 1)

print("== (A) grid D(a) = E_a(X) - E_a(U), certified balls (direct and Fourier) ==")
grid = [fmpq(k, 100) for k in range(1, 301)]
rows = []
allover = True
for af in grid:
    a = arb(af)
    fa = float(af.p) / float(af.q)
    Dd = energy_gauss_direct(X, L, a, M_direct(fa)) - energy_gauss_direct(U, L, a, M_direct(fa))
    Df = diff_gauss_fourier(X, U, L, a, M_fourier(fa))
    ov = Dd.overlaps(Df)
    allover &= ov
    sgn = '-' if (Df < 0 and Dd < 0) else ('+' if (Df > 0 and Dd > 0) else '?')
    rows.append((fa, Dd, Df, sgn))
print("direct/Fourier overlap at all 300 grid points:", allover)
for fa, Dd, Df, sgn in rows:
    if abs(fa * 100 - round(fa * 100)) < 1e-9 and (round(fa * 100) % 10 == 0 or 95 <= round(fa*100) <= 110):
        print(f"a={fa:5.2f}  D={Df.str(15):40s} sign {sgn}")
signs_ = ''.join(r[3] for r in rows)
print("sign string over a=0.01..3.00:", signs_)
changes = [i for i in range(1, len(rows)) if rows[i][3] != rows[i - 1][3]]
print("sign changes between grid indices:", [(rows[i-1][0], rows[i][0]) for i in changes])

print("\n== (B) rigorous sign of H(q) on q in (0, q(3)] ==")
d = [0, 2, -12, 2, 16, 2, -12, 2]
def H(Qb, M=40):
    s = arb(0)
    for m in range(1, M + 1):
        if d[m % 8]:
            s += d[m % 8] * ipow(Qb, m * m - 1)
    # tail: |d|<=16, sum_{m>M} q^{m^2-1} <= q^{(M+1)^2-1}/(1-q^{2M+3}) for q<1
    qu = arb(Qb.upper())
    tail = 16 * qu ** ((M + 1) ** 2 - 1) / (1 - qu ** (2 * M + 3))
    return ball_err(s, tail)
def dH(Qb, M=40):
    s = arb(0)
    for m in range(2, M + 1):
        if d[m % 8]:
            s += d[m % 8] * (m * m - 1) * ipow(Qb, m * m - 2)
    qu = arb(Qb.upper())
    # tail of derivative: sum_{m>M} 16 (m^2-1) q^{m^2-2} <= 16 sum_{n>=(M+1)^2} n q^{n-2}
    n0 = (M + 1) ** 2
    tail = 16 * qu ** (n0 - 2) * (arb(n0) / (1 - qu) + qu / (1 - qu) ** 2)
    return ball_err(s, tail)

q3 = (-PI ** 2 / 48).exp()
print("q(3) = exp(-pi^2/48) =", q3.str(15))
qmax = fmpq(8142, 10000)
assert arb(qmax) > q3
# adaptive bisection on [0, qmax]
pos, neg, unk = [], [], []
stack = [(fmpq(0), qmax)]
while stack:
    lo, hi = stack.pop()
    Qb = arb(lo).union(arb(hi))
    h = H(Qb)
    if h > 0:
        pos.append((lo, hi))
    elif h < 0:
        neg.append((lo, hi))
    elif hi - lo < fmpq(1, 10 ** 12):
        unk.append((lo, hi))
    else:
        mid = (lo + hi) / 2
        stack += [(lo, mid), (mid, hi)]
unk.sort()
print(f"intervals: H>0: {len(pos)}, H<0: {len(neg)}, undecided (width<1e-12): {len(unk)}")
ulo = min(u[0] for u in unk); uhi = max(u[1] for u in unk)
print("undecided region ~ [%.15f, %.15f]" % (float(ulo.p)/float(ulo.q), float(uhi.p)/float(uhi.q)))
# check positive region is [0, ulo], negative region is [uhi, qmax]
maxpos = max(p[1] for p in pos); minneg = min(n[0] for n in neg)
print("all H>0 intervals lie left of undecided region:", maxpos <= ulo, "; all H<0 right of it:", minneg >= uhi)
# root bracket with derivative check
blo = fmpq(int(float(ulo.p) / float(ulo.q) * 1e9) , 10 ** 9)
bhi = fmpq(int(float(uhi.p) / float(uhi.q) * 1e9) + 1, 10 ** 9)
Hlo, Hhi = H(arb(blo)), H(arb(bhi))
dHb = dH(arb(blo).union(arb(bhi)))
print("bracket q* in [", blo, ",", bhi, "]  H(lo) =", Hlo.str(10), " H(hi) =", Hhi.str(10),
      " certified sign change:", Hlo > 0 and Hhi < 0, "; H' on bracket:", dHb.str(10), " <0:", dHb < 0)
# refine root with interval Newton-free bisection to 1e-30 using point evaluations
lo, hi = arb(blo), arb(bhi)
for _ in range(110):
    mid = (lo + hi) / 2
    hm = H(mid)
    if hm > 0:
        lo = mid
    elif hm < 0:
        hi = mid
    else:
        break
qstar = lo.union(hi)
astar = PI ** 2 / (16 * (-qstar.log()))
print("q* =", qstar.str(25))
print("a* = pi^2/(16 ln(1/q*)) =", astar.str(25))
ac = PI ** 2 / (16 * arb(4).log())
print("paper's sufficient bound: q<=1/4 <=> a <= pi^2/(16 ln 4) =", ac.str(20))
print("ratio a*/a_c =", (astar / ac).str(10))
# independent check at bracket ends in a via the generic code (direct & fourier)
alo = fmpq(int(float(astar.mid()) * 10 ** 8), 10 ** 8)
ahi = alo + fmpq(1, 10 ** 8)
for aa in (alo, ahi):
    fa = float(aa.p) / float(aa.q)
    Dd = energy_gauss_direct(X, L, arb(aa), M_direct(fa)) - energy_gauss_direct(U, L, arb(aa), M_direct(fa))
    Df = diff_gauss_fourier(X, U, L, arb(aa), M_fourier(fa))
    print(f"  a={fa:.8f}: D direct={Dd.str(8)}  D fourier={Df.str(8)}  sign certain: {(Dd<0 and Df<0) or (Dd>0 and Df>0)}")
# whole-range statement in a
print("=> For a in (0, a*) : E_a(X) < E_a(U); for a in (a*, 3]: E_a(X) > E_a(U) (rigorous, unique crossing).")

print("\n== (C) Y_s family: certify E_a(Y_s) < E_a(U) ==")
s_list = [fmpq(1, 1000)] + [fmpq(k, 50) for k in range(1, 50)] + [fmpq(999, 1000)]
neg_s = [fmpq(-1, 1000), fmpq(-1, 2), fmpq(-999, 1000)]
for name, a in (("a=1/4", arb(fmpq(1, 4))), ("a=a_c=pi^2/(16 ln4) (q=1/4)", ac)):
    fa = float(a.mid())
    EUd = energy_gauss_direct(U, L, a, M_direct(fa))
    ok_all = True
    worst = None
    out = []
    for s in s_list + neg_s:
        Ys = [fmpq(0), 1 + s, fmpq(2), 3 - s]
        if s < 0:
            Ys = [fmpq(0), 1 + s, fmpq(2), 3 - s]
        Dd = energy_gauss_direct(Ys, L, a, M_direct(fa)) - EUd
        Df = diff_gauss_fourier(Ys, U, L, a, M_fourier(fa))
        ok = (Dd < 0) and (Df < 0) and Dd.overlaps(Df)
        ok_all &= ok
        out.append((s, Df))
        rel = Df / (s * s)
        if worst is None or float(rel.mid()) > float(worst[1].mid()):
            worst = (s, rel)
    print(f"{name}: all {len(out)} values certified E(Y_s)-E(U) < 0 (direct & Fourier, overlapping): {ok_all}")
    for s, Df in out:
        if s in (fmpq(1, 1000), fmpq(1, 50), fmpq(1, 2), fmpq(49, 50), fmpq(999, 1000), fmpq(-1, 1000)):
            print(f"   s={str(s):9s} E(Y_s)-E(U) = {Df.str(12)}")
    print(f"   max over grid of (E(Y_s)-E(U))/s^2 = {worst[1].str(10)} at s={worst[0]}")
    # compare with the paper's guaranteed lower bound on the gain: (sqrt(pi/a)/16)*(8q - 16 pi^2 q^4/(1-4q^2)) s^2
    q = (-PI ** 2 / (16 * a)).exp()
    lb = (PI / a).sqrt() / 16 * (8 * q - 16 * PI ** 2 * q ** 4 / (1 - 4 * q * q))
    print(f"   paper's bound guarantees E(U)-E(Y_s) >= {lb.str(10)} * s^2 ; q = {q.str(12)}")

print("\n== (D) optimal s in the Y_s family at a = 1/4 (float, then Arb at chosen points) ==")
from scipy.optimize import minimize_scalar
qf = math.exp(-math.pi ** 2 / 4)
def Rfloat(s, q=qf, M=30):
    tot = 0.0
    for m in range(1, M):
        if m % 2 == 1:
            sm2 = 4 * math.sin(math.pi * m * s / 2) ** 2
        elif m % 4 == 2:
            sm2 = (2 + 2 * math.cos(math.pi * m * s / 2)) ** 2
        else:
            sm2 = 16 * math.sin(math.pi * m * s / 4) ** 4
        tot += 2 * q ** (m * m) * sm2
    return tot
# validate the closed-form |S_m(Y_s)|^2 against generic code at a random s
sv = fmpq(37, 100)
Ys = [fmpq(0), 1 + sv, fmpq(2), 3 - sv]
Rg = Q_gauss_fourier(Ys, L, arb(fmpq(1, 4)), 30) / ((PI * 4).sqrt() / 4)
print("closed-form R(Y_0.37) =", Rfloat(0.37), " generic Arb =", Rg.str(15))
pref = math.sqrt(4 * math.pi) / 16
ss = np.linspace(1e-6, 1, 200001)
Es = np.array([1 - pref * Rfloat(s) for s in ss[::100]])
imin = int(np.argmin(Es))
print("coarse scan: min E over s in (0,1] at s =", ss[::100][imin], " E =", Es[imin])
dE = np.diff(Es)
print("E(Y_s) strictly decreasing on scan grid (0,1]:", bool(np.all(dE < 0)))
res = minimize_scalar(lambda s: 1 - pref * Rfloat(s), bounds=(0.0, 1.0), method='bounded', options={'xatol': 1e-12})
print("scipy bounded minimiser on [0,1]: s =", res.x, " E =", res.fun)
# Arb value at s -> 1 (collided limit configuration (0,2,2,2)) and closed form 1 - pref*8*sum_{m odd} q^{m^2}
a = arb(fmpq(1, 4))
q = (-PI ** 2 / 4).exp()
Rlim = 8 * sum((q ** (m * m) for m in range(1, 40, 2)), arb(0))
Elim = 1 - (PI / a).sqrt() / 16 * Rlim
print("inf over family (s->1, limit cell (0,2,2,2), not admissible): E =", Elim.str(20))
for sv in (fmpq(99, 100), fmpq(999, 1000), fmpq(9999, 10000)):
    Ys = [fmpq(0), 1 + sv, fmpq(2), 3 - sv]
    print(f"   E(Y_{sv}) =", energy_gauss_fourier(Ys, L, a, 30).str(20))
print("   E(X)=E(Y_1/2) =", energy_gauss_fourier(X, L, a, 30).str(20))

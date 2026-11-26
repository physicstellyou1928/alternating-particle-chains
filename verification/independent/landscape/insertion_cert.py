"""Explicit strictly-ordered finite competitors below b_d, certified with Arb.

Cell of N0 = M0 + 2 sites, L = N0 (density 1): M0 alternating lattice sites at y_j = j t,
t = N0/M0, plus one +- pair (charges -1, +1) at t/2 -+ delta/2 inside the first lattice gap.
Order: +(0), -(t/2-delta/2), +(t/2+delta/2), -(t), +(2t), ...  (strictly alternating).

E_comp = 1 - (1/N0) [ M0 V(sqrt(b) t) + 4 phi(t/2 + delta/2) + 2 K_L(0) - 2 K_L(delta) ],
phi(y) = sum_{j in Z} (-1)^j f(y - j t),  K_L(z) = sum_k f(z + k L),  f(r) = exp(-b r^2),
E_U   = 1 - V(sqrt b),  V(s) = sum_m (-1)^m exp(-s^2 m^2).
All sums truncated with rigorous geometric tail bounds added as ball radii.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, math
from fractions import Fraction as Fr
from flint import arb, ctx
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain import Chain

ctx.prec = 256


def arb_q(x):
    x = Fr(x)
    return arb(x.numerator) / arb(x.denominator)


def tail_bound(b, step, J):
    """bound for 2 * sum_{n>=J} exp(-b (n step)^2), b, step > 0 (floats ok, rounded up)."""
    bs2 = float(b) * float(step) ** 2 * 0.999999
    first = math.exp(-bs2 * J * J)
    ratio = math.exp(-bs2 * (2 * J + 1))
    return 2 * first / (1 - ratio) * 1.000001


def V_arb(b, t, J=40):
    # sum_{m in Z} (-1)^m exp(-b t^2 m^2); dropped |m| > J
    s = arb(1)
    for m in range(1, J + 1):
        s += 2 * (-1) ** m * (-(b * t * t * m * m)).exp()
    return s + arb(0, tail_bound(float(b.mid()), float(t.mid()), J + 1))


def phi_arb(b, t, y, J=40):
    # y in [0, t]: |y - j t| >= (|j|-1) t, so terms |j| >= J+1 bounded by 2 sum_{n>=J} e^{-b n^2 t^2}
    s = arb(0)
    for j in range(-J, J + 1):
        s += (-1) ** j * (-(b * (y - j * t) ** 2)).exp()
    return s + arb(0, tail_bound(float(b.mid()), float(t.mid()), J))


def KL_arb(b, L, z, Kmax=3):
    s = arb(0)
    for k in range(-Kmax, Kmax + 1):
        s += (-(b * (z + k * L) ** 2)).exp()
    return s + arb(0, tail_bound(float(b.mid()), float(L.mid()), Kmax))


def competitor(b, N0, delta):
    M0 = N0 - 2
    t = arb_q(Fr(N0, M0)); L = arb(N0)
    bb = arb_q(b); dd = arb_q(delta)
    Q = M0 * V_arb(bb, t) + 4 * phi_arb(bb, t, t / 2 + dd / 2) + 2 * KL_arb(bb, L, arb(0)) - 2 * KL_arb(bb, L, dd)
    Ec = 1 - Q / N0
    EU = 1 - V_arb(bb, arb(1))
    return Ec, EU


def float_direct(b, N0, delta):
    M0 = N0 - 2
    t = N0 / M0
    x = [0.0, t / 2 - delta / 2, t / 2 + delta / 2] + [j * t for j in range(1, M0)]
    x = np.array(sorted(x))
    ch = Chain(N0, float(b))
    return ch.energy_x(x), ch.uniform_energy()


def Vf(s):
    return 1 + 2 * sum((-1) ** m * math.exp(-(s * m) ** 2) for m in range(1, 30))


out = []
# 1) cross-check closed form vs direct pair sum for moderate cells
for b, N0, delta in [(Fr(2), 12, Fr(1, 10)), (Fr(23, 10), 30, Fr(1, 1000)), (Fr(24, 10), 60, Fr(1, 10**6))]:
    Ec, EU = competitor(b, N0, delta)
    Ed, EUd = float_direct(float(b), N0, float(delta))
    print(f'cross-check b={float(b)} N0={N0} delta={float(delta)}: Arb {Ec.str(16)} direct {Ed:.16f}  EU {EU.str(14)} vs {EUd:.14f}')

# 2) for b just below b_d choose the best one-pair cell and certify E_comp < E_U
bd = 2.47416701001529381
for b in [Fr(2), Fr(22, 10), Fr(23, 10), Fr(24, 10), Fr(245, 100), Fr(247, 100), Fr(2473, 1000), Fr(2474, 1000), Fr(24741, 10000)]:
    s = math.sqrt(float(b))
    # float scan for best N0 (one pair per cell): gain = V(s) - (M0/N0) V(s N0/M0)
    best = None
    N0 = 4
    cand = list(range(4, 2000, 2)) + list(range(2000, 400000, 50))
    for N0 in cand:
        M0 = N0 - 2
        g = (M0 / N0) * Vf(s * N0 / M0) - Vf(s)  # >0 means competitor lower
        if best is None or g > best[1]:
            best = (N0, g)
    N0 = best[0] + (best[0] % 2)
    delta = Fr(1, 10**9)
    Ec, EU = competitor(b, N0, delta)
    diff = Ec - EU
    cert = bool(diff < 0)
    # closed-form coincident limit (delta = 0) and insertion bound with t = N0/M0
    rec = {'b': str(b), 'b_float': float(b), 'b_d_minus_b': bd - float(b), 'N0': N0, 'M0': N0 - 2, 't': (N0) / (N0 - 2),
           'delta': str(delta), 'E_comp': Ec.str(20), 'E_U': EU.str(20), 'E_comp_minus_E_U': diff.str(10),
           'certified_E_comp_lt_E_U': cert, 'float_gain_coincident': best[1]}
    out.append(rec)
    print(rec, flush=True)
json.dump(out, open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'insertion_cert.json'), 'w'), indent=1)

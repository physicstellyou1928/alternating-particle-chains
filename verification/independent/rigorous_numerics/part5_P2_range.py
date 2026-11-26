"""Part (5), numerical (float): actual q-range of Prop P2.
For N=L=4, Y_s = (0,1+s,2,3-s): R(Y_s) - R(U) = sum_m q^{m^2}(|S_m(Y_s)|^2 - |S_m(U)|^2), with
  m odd: |S_m|^2 = 4 sin^2(pi m s/2);  m = 2 mod 4: (2+2cos(pi m s/2))^2 (U: 16);  m = 0 mod 4: 16 sin^4(pi m s/4)
(closed forms derived in part2/part3 and validated against generic Arb code).
q_P2 := sup{q : R(Y_s) > R(U) for all s in (0,1)}. Compare with the paper's q <= 1/4, with the
local threshold q_s (s->0) and with the X-crossing q* (s=1/2).
Also: the constant in the paper's proof works as long as 2 pi^2 q^3 + 4 q^2 < 1.
"""
import numpy as np
from scipy.optimize import brentq

def dR_over_s2(q, s, M=40):
    tot = np.zeros_like(s)
    for m in range(1, M):
        w = q ** (m * m)
        if w < 1e-300:
            break
        if m % 2 == 1:
            d = 4 * np.sin(np.pi * m * s / 2) ** 2
        elif m % 4 == 2:
            d = (2 + 2 * np.cos(np.pi * m * s / 2)) ** 2 - 16
        else:
            d = 16 * np.sin(np.pi * m * s / 4) ** 4
        tot += 2 * w * d
    return tot / s ** 2

s = np.concatenate([np.logspace(-6, -2, 200), np.linspace(0.01, 0.999999, 20000)])
def minval(q):
    v = dR_over_s2(q, s)
    i = int(np.argmin(v))
    return v[i], s[i]

for q in (0.25, 0.4, 0.5, 0.505, 0.506, 0.507, 0.51, 0.55):
    v, si = minval(q)
    print(f"q={q:6.3f}: min_s (R(Y_s)-R(U))/s^2 = {v: .6e} at s={si:.6f}")
qP2 = brentq(lambda q: minval(q)[0], 0.4, 0.55, xtol=1e-13)
aP2 = np.pi ** 2 / (16 * np.log(1 / qP2))
print(f"q_P2 ~ {qP2:.12f}  (a_P2 = pi^2/(16 ln(1/q)) ~ {aP2:.12f}); minimiser s at q_P2: {minval(qP2)[1]:.3e}")
qc = brentq(lambda q: 2 * np.pi ** 2 * q ** 3 + 4 * q * q - 1, 0.1, 0.5, xtol=1e-15)
print(f"paper's proof inequality 2pi^2 q^3 < 1-4q^2 holds for q < {qc:.12f} (a < {np.pi**2/(16*np.log(1/qc)):.12f})")
qt = brentq(lambda q: 8 * q ** 3 + q ** 4 - 1, 0.1, 0.9, xtol=1e-15)
print(f"Theorem's inequality 8q^3+q^4<1 holds for q < {qt:.12f} (a < {np.pi**2/(16*np.log(1/qt)):.12f})")

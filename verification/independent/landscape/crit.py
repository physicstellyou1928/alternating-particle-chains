"""High-precision thresholds b_s, b_d (mpmath) with Arb sign certificates,
finite-N Hessian thresholds and finite-N coincident-pair insertion thresholds.

D(b) = sum_{m>=1} m^2 (-1)^{m+1} (2 b m^2 - 1) e^{-b m^2}
J(s) = s V'(s) - V(s) = -1 + 2 sum_{m>=1} (-1)^{m+1} (2 b m^2 + 1) e^{-b m^2},  b = s^2
Lambda_b(k) = sum_{m>=1} (-1)^{m+1} (2 b m^2 - 1) e^{-b m^2} (1 - cos m k)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json
import mpmath as mp
from flint import arb, ctx

mp.mp.dps = 50
MM = 60  # terms; for b >= 0.05 the dropped tail is < e^{-180}


def D(b):
    b = mp.mpf(b)
    return mp.fsum(m * m * (-1) ** (m + 1) * (2 * b * m * m - 1) * mp.e ** (-b * m * m) for m in range(1, MM))


def Jb(b):
    b = mp.mpf(b)
    return -1 + 2 * mp.fsum((-1) ** (m + 1) * (2 * b * m * m + 1) * mp.e ** (-b * m * m) for m in range(1, MM))


def V(s):
    s = mp.mpf(s)
    if s < 1:  # Poisson dual, rapidly convergent for small s
        return mp.sqrt(mp.pi) / s * mp.fsum(mp.e ** (-(mp.pi * (j + mp.mpf(1) / 2) / s) ** 2) for j in range(-40, 40))
    return 1 + 2 * mp.fsum((-1) ** m * mp.e ** (-(s * m) ** 2) for m in range(1, MM))


def Lam(b, k):
    b = mp.mpf(b)
    return mp.fsum((-1) ** (m + 1) * (2 * b * m * m - 1) * mp.e ** (-b * m * m) * (1 - mp.cos(m * k)) for m in range(1, MM))


# ---------- Arb versions (rigorous enclosures; tail m >= 40 bounded crudely) ----------
ctx.prec = 300


def arb_tail(b_lo):
    # |term_m| <= m^4 (2 b m^2 + 1) e^{-b m^2}, b in [b_lo, 4]; for m >= 40 and b_lo >= 1 the sum is
    # far below 2^-1000 (each term <= 40^6*9*e^{-1600}); radius 1e-600 is generous.
    assert b_lo >= 1
    return arb(0, mp.mpf('1e-600'))


def D_arb(b):
    b = arb(b)
    s = arb(0)
    for m in range(1, 40):
        s += m * m * (-1) ** (m + 1) * (2 * b * m * m - 1) * (-(b * m * m)).exp()
    return s + arb_tail(1)


def J_arb(b):
    b = arb(b)
    s = arb(-1)
    for m in range(1, 40):
        s += 2 * (-1) ** (m + 1) * (2 * b * m * m + 1) * (-(b * m * m)).exp()
    return s + arb_tail(1)


out = {}
b_s = mp.findroot(D, mp.mpf('1.08'))
b_d = mp.findroot(Jb, mp.mpf('2.47'))
out['b_s'] = mp.nstr(b_s, 40)
out['b_d'] = mp.nstr(b_d, 40)
out['s_d'] = mp.nstr(mp.sqrt(b_d), 40)
print('b_s =', out['b_s'])
print('b_d =', out['b_d'])
# Arb sign certificates at rational endpoints around the claimed brackets
for name, fn, lo, hi in [('D', D_arb, '1.08182608', '1.08182609'), ('J', J_arb, '2.47416700', '2.47416702')]:
    a_lo = fn(arb(lo)); a_hi = fn(arb(hi))
    ok = (a_lo < 0 and a_hi > 0) or (a_lo > 0 and a_hi < 0)
    print(f'Arb {name}({lo}) = {a_lo.str(8)}, {name}({hi}) = {a_hi.str(8)}, certified sign change: {ok}')
    out[f'arb_{name}_signchange_{lo}_{hi}'] = bool(ok)
# tighter certified brackets
for name, fn, r in [('D', D_arb, b_s), ('J', J_arb, b_d)]:
    eps = mp.mpf('1e-30')
    lo = mp.nstr(r - eps, 45); hi = mp.nstr(r + eps, 45)
    a_lo = fn(arb(lo)); a_hi = fn(arb(hi))
    ok = (a_lo < 0) != (a_hi < 0) and not a_lo.contains(0) and not a_hi.contains(0)
    print(f'Arb {name}: sign change certified in [{lo}, {hi}]: {ok}')
    out[f'arb_{name}_tight'] = [lo, hi, bool(ok)]

# sign scans (numerical only) to check uniqueness of zeros on (0.05, 12]
import numpy as np
grid = [mp.mpf(x) for x in np.linspace(0.05, 12, 2400)]
sD = [mp.sign(D(x)) for x in grid]
sJ = [mp.sign(Jb(x)) for x in grid]
chD = [float(grid[i]) for i in range(1, len(grid)) if sD[i] != sD[i - 1]]
chJ = [float(grid[i]) for i in range(1, len(grid)) if sJ[i] != sJ[i - 1]]
print('D sign changes on grid:', chD, ' J sign changes:', chJ)
out['D_sign_changes_grid'] = chD; out['J_sign_changes_grid'] = chJ
# check V''(s) = -4 D(s^2) and J = sV' - V numerically at a few points
for s in [mp.mpf('0.8'), mp.mpf('1.3'), mp.mpf('1.6')]:
    print('check V\'\'=-4D:', mp.nstr(mp.diff(V, s, 2) + 4 * D(s * s), 5), ' J=sV\'-V:', mp.nstr(s * mp.diff(V, s) - V(s) - Jb(s * s), 5))

# ---------- finite-N Hessian thresholds ----------
# b_loc(N,l): root of Lambda_b(2 pi l / N) in b; b_loc(N) = max_l
loc = {}
for N in [4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 128, 256, 1024]:
    best = None; per = {}
    for l in range(1, N // 2 + 1):
        k = 2 * mp.pi * l / N
        f = lambda b: Lam(b, k)
        # scan for last sign change
        bs = [mp.mpf(x) for x in np.linspace(0.05, 3, 300)]
        vals = [f(x) for x in bs]
        roots = []
        for i in range(1, len(bs)):
            if vals[i] * vals[i - 1] < 0:
                roots.append(mp.findroot(f, (bs[i - 1], bs[i]), solver='anderson'))
        per[l] = [mp.nstr(r, 15) for r in roots]
        if roots:
            r = max(roots)
            if best is None or r > best[0]:
                best = (r, l)
    loc[N] = {'b_loc': mp.nstr(best[0], 15) if best else None, 'mode_l': best[1] if best else None,
              'per_mode_roots': per if N <= 16 else None}
    print('N', N, 'Hessian threshold b_loc =', loc[N]['b_loc'], 'mode l =', loc[N]['mode_l'],
          per if N <= 12 else '')
out['hessian_thresholds'] = loc

# ---------- finite-N coincident-pair insertion thresholds ----------
# Energy of M equally spaced alternating sites in length N plus (N-M)/2 coincident pairs:
#   E_ins = 1 - (M/N) V(sqrt(b) N / M);  E(U) = 1 - V(sqrt b).
ins = {}
import math
def Vf(s):
    if s < 1:
        return math.sqrt(math.pi)/s*sum(math.exp(-(math.pi*(j+0.5)/s)**2) for j in range(-12, 12))
    return 1 + 2*sum((-1)**m*math.exp(-(s*m)**2) for m in range(1, 30))
for N in [4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 128, 256, 1024, 4096]:
    best = None
    Ms = range(2, N, 2) if N <= 64 else range(N - 10, N, 2)
    for M in Ms:
        t = N / M
        gf = lambda b: (M * Vf(math.sqrt(b) * t) - N * Vf(math.sqrt(b))) / N
        bs = np.linspace(0.02, 3, 600)
        vals = [gf(x) for x in bs]
        for i in range(1, len(bs)):
            if vals[i] * vals[i - 1] < 0:
                tm = mp.mpf(N) / M
                g = lambda b: (M * V(mp.sqrt(b) * tm) - N * V(mp.sqrt(b))) / N
                r = mp.findroot(g, (mp.mpf(bs[i - 1]), mp.mpf(bs[i])), solver='anderson')
                if best is None or r > best[0]:
                    best = (r, M)
    ins[N] = {'b_ins': mp.nstr(best[0], 15), 'M': best[1]}
    print('N', N, 'coincident-insertion threshold b_ins =', ins[N]['b_ins'], 'with M =', best[1], flush=True)
out['insertion_thresholds'] = ins
json.dump(out, open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'crit.json'), 'w'), indent=1)

#!/usr/bin/env python3
"""Floating-point (mpmath, 30 digits) recomputation of the Gaussian thresholds quoted in
notes/chain-stability.md, from my own formulas:
  b_s: zero of D(b) = sum_{m>=1} m^2 (-1)^{m+1} (2 b m^2 - 1) e^{-b m^2}
       (long-wave Hessian coefficient of the uniform alternating chain, b = a h^2)
  b_d: s^2 where s>0 is the zero of J(s) = s V'(s) - V(s), V(s) = sum_{m in Z} (-1)^m e^{-s^2 m^2}
       (maximiser of V(s)/s; insertion competitors beat U iff V(s)/s is not maximal at s=sqrt(b)).
Also checks D directly against a finite-difference second variation of E for a long-wave
perturbation on a large cell (independent of the closed form)."""
import mpmath as mp
mp.mp.dps = 30

def D(b):
    return mp.nsum(lambda m: m**2 * (-1)**(int(m) + 1) * (2*b*m**2 - 1) * mp.e**(-b*m**2), [1, mp.inf])

def V(s):
    return 1 + 2*mp.nsum(lambda m: (-1)**int(m) * mp.e**(-s**2*m**2), [1, mp.inf])

def Vp(s):
    return 2*mp.nsum(lambda m: (-1)**int(m) * (-2*s*m**2) * mp.e**(-s**2*m**2), [1, mp.inf])

def J(s):
    return s*Vp(s) - V(s)

bs = mp.findroot(D, 1.08)
sd = mp.findroot(J, mp.sqrt(2.47))
print("b_s =", mp.nstr(bs, 15), " (note claims 1.08182608 < b_s < 1.08182609)")
print("b_d =", mp.nstr(sd**2, 15), " (note claims 2.47416700 < b_d < 2.47416702)")
print("sign checks: D(1.0)=", mp.nstr(D(1.0), 6), " D(1.2)=", mp.nstr(D(1.2), 6))
for s2 in [1.0, 2.0, 2.4, 2.474, 2.475, 3.0, 4.0]:
    s = mp.sqrt(s2)
    print(f"  b={s2}: V(s)/s = {mp.nstr(V(s)/s, 12)}")

# independent finite-difference check of the long-wave Hessian sign on a cell of N sites
def energy(gaps, a):
    # E per particle for Gaussian exp(-a r^2): E = (2/N) sum_i sum_{m>=1} (-1)^{m+1} f(S_{i,m})
    N = len(gaps)
    tot = mp.mpf(0)
    for i in range(N):
        S = mp.mpf(0)
        for m in range(1, 12*N):
            S += gaps[(i + m - 1) % N]
            term = mp.e**(-a*S*S)
            tot += (1 if m % 2 == 1 else -1) * term
            if term < mp.mpf(10)**-40:
                break
    return 2*tot/N

mp.mp.dps = 40
N = 40
for b in [1.0, 1.06, 1.10, 1.2]:
    a = mp.mpf(b)  # h = 1
    eps = mp.mpf(10)**-6
    gaps0 = [mp.mpf(1)]*N
    pert = [mp.cos(2*mp.pi*k/N) for k in range(N)]   # longest-wave mode, zero mean
    gp = [g + eps*p for g, p in zip(gaps0, pert)]
    gm = [g - eps*p for g, p in zip(gaps0, pert)]
    sec = (energy(gp, a) + energy(gm, a) - 2*energy(gaps0, a)) / eps**2
    print(f"  N={N}, b={b}: second variation along longest wave = {mp.nstr(sec, 8)}")

"""Critic check 5: Arb (python-flint) certification of the 2D finding of c4 at alpha = 0.3 and 0.5.
Claim to certify:  E+-[C'] > max over the 12 index-6 period lattices Lam of A2 of E+-[A2,Lam]
for f(s)=exp(-alpha s), N=6, where C' = two 3-point clusters (spacing delta=1/1000) at 0 and the deep
hole of a hexagonal period lattice of covolume 6.
Lower bound for C': min over ALL 20 neutral phi of certified balls.
Upper bound for A2: for each Lam, ONE explicit phi (the float argmin) with certified E(A2,Lam,phi);
since E+-[A2,Lam] = min_phi <= that value, this bounds E+-[A2,Lam] from above.
K(v) = (pi/alpha)/covol * sum_{k in Lam*} exp(-|k|^2/(4 alpha)) cos(k.v); truncation |m|,|n|<=M,
tail bound: |m b1+n b2| >= s_min*max(|m|,|n|) with s_min = smallest singular value of the dual basis
(computed in Arb from the Gram matrix), number of (m,n) with max = j is 8j, |cos|<=1:
  tail <= (pi/alpha)/covol * sum_{j>M} 8 j exp(-s_min^2 j^2/(4 alpha)).
"""
import itertools
from flint import arb, ctx
import numpy as np
ctx.prec = 200

sqrt3 = arb(3).sqrt()
c = (arb(2)/sqrt3).sqrt()
def vec(x, y): return (arb(x) if not isinstance(x, arb) else x, arb(y) if not isinstance(y, arb) else y)
e1 = (c, arb(0)); e2 = (c/2, c*sqrt3/2)
def add(u, v): return (u[0]+v[0], u[1]+v[1])
def mul(s, u): return (s*u[0], s*u[1])
def sub(u, v): return (u[0]-v[0], u[1]-v[1])
def dot(u, v): return u[0]*v[0]+u[1]*v[1]
PI = arb.pi()

def make_kernel(A0, A1, alpha, M=30):
    det = A0[0]*A1[1]-A0[1]*A1[0]
    cov = abs(det)
    # dual basis: B0.A0=2pi, B0.A1=0, B1.A0=0, B1.A1=2pi
    B0 = (2*PI*A1[1]/det, -2*PI*A1[0]/det)
    B1 = (-2*PI*A0[1]/det, 2*PI*A0[0]/det)
    g11, g12, g22 = dot(B0, B0), dot(B0, B1), dot(B1, B1)
    tr, dt = g11+g22, g11*g22-g12*g12
    lam_min = (tr - (tr*tr-4*dt).sqrt())/2           # smallest eigenvalue of Gram = s_min^2
    pref = (PI/alpha)/cov
    ks = []
    for m in range(-M, M+1):
        for n in range(-M, M+1):
            k = add(mul(arb(m), B0), mul(arb(n), B1))
            w = (-(dot(k, k))/(4*alpha)).exp()
            ks.append((k, w))
    tail = arb(0)
    for j in range(M+1, M+200):
        tail += 8*j*(-(lam_min*j*j)/(4*alpha)).exp()
    # crude bound for j >= M+200: geometric, terms tiny; add 2x last term*1000 as safety (terms decay superexp.)
    tail = pref*(tail*2)
    def K(v):
        s = arb(0)
        for k, w in ks:
            s += w*dot(k, v).cos()
        return pref*s + arb(0, tail.upper())  # ball widened by +-tail
    return K, lam_min, tail

def energy(T, K, phi):
    N = len(T)
    tot = arb(0)
    for i in range(N):
        for j in range(N):
            tot += phi[i]*phi[j]*K(sub(T[i], T[j]))
    return (tot - N)/N

delta = arb(1)/1000
u = (arb(1), arb(0))
s6 = arb(6).sqrt()
Ac0, Ac1 = mul(s6, e1), mul(s6, e2)
w = mul(arb(1)/3, add(Ac0, Ac1))
Tc = [mul(arb(0), u), mul(delta, u), mul(2*delta, u), w, add(w, mul(delta, u)), add(w, mul(2*delta, u))]

for alpha_s in ("0.3", "0.5"):
    alpha = arb(alpha_s)
    Kc, lmin, tail = make_kernel(Ac0, Ac1, alpha)
    comp_vals = []
    for plus in itertools.combinations(range(6), 3):
        phi = [1 if i in plus else -1 for i in range(6)]
        comp_vals.append(energy(Tc, Kc, phi))
    comp_lower = min(v.lower() for v in comp_vals)
    comp_min_mid = min(float(v.mid()) for v in comp_vals)
    print(f"alpha={alpha_s}: competitor E+- in [{comp_lower}, ...], float min {comp_min_mid:.12f}; "
          f"tail bound {float(tail.upper()):.1e}")
    worst_upper = None
    for a in (1, 2, 3, 6):
        d = 6//a
        for b in range(a):
            A0 = mul(arb(a), e1); A1 = add(mul(arb(b), e1), mul(arb(d), e2))
            T = [add(mul(arb(i), e1), mul(arb(j), e2)) for i in range(a) for j in range(d)]
            K, _, _ = make_kernel(A0, A1, alpha)
            # pick phi = float argmin (evaluate all 20 at midpoint, then certify the chosen one)
            best = None
            for plus in itertools.combinations(range(6), 3):
                phi = [1 if i in plus else -1 for i in range(6)]
                v = energy(T, K, phi)
                if best is None or float(v.mid()) < float(best[0].mid()):
                    best = (v, phi)
            up = best[0].upper()
            worst_upper = up if worst_upper is None or up > worst_upper else worst_upper
    print(f"   A2: max over 12 Lam of certified upper bound of E+- = {worst_upper}")
    print(f"   certified competitor - A2 >= {comp_lower - worst_upper}  ->  "
          f"{'CERTIFIED: competitor beats A2' if comp_lower > worst_upper else 'not certified'}")

"""Critic check 3 (mpmath, 30 digits; floating point with negligible, explicitly bounded truncation).
notes/chain-stability.md claims: for f_alpha(r)=exp(-r^alpha), equal spacing is optimal at every
density and even period iff 0<alpha<=1; for alpha>1 it fails at high density.
For 1<alpha<=2, F(s)=exp(-s^(alpha/2)) is CM (s^(alpha/2) Bernstein), so these are further members of
BKN's class. Check:
 (1) T(h)/h with T(h)=sum_j (-1)^j f(|j|h) (=1-E(U_h)) : monotone for alpha=1, not for alpha>1.
 (2) explicit strictly ordered N=4 cell (dipole + nearly coincident pair) beating U for alpha=1.5, 1.2
     at high density, by a direct real-space evaluation of BKN's energy.
"""
import mpmath as mp
mp.mp.dps = 30

def f(r, a):
    return mp.e**(-(abs(r))**a)

def T(h, a):
    # alternating sum over all j in Z; truncate where f < 1e-45 (terms monotone decreasing, alternating)
    J = int(mp.ceil((mp.mpf(104)**(mp.mpf(1)/a))/h)) + 2
    return 1 + 2*mp.fsum(((-1)**j)*f(j*h, a) for j in range(1, J))

print("(1) T(h)/h  [= (1-E(U_h))/h]")
hs = [mp.mpf(x) for x in ("0.02", "0.05", "0.1", "0.2", "0.5", "1", "1.5", "2", "3")]
for a in (mp.mpf(1), mp.mpf("1.2"), mp.mpf("1.5"), mp.mpf(2)):
    vals = [T(h, a)/h for h in hs]
    print(f"alpha={float(a)}: " + "  ".join(f"h={float(h)}:{float(v):.6f}" for h, v in zip(hs, vals)))
print("   alpha=1 exact check tanh(h/2)/h at h=0.5:", float(mp.tanh(0.25)/0.5))

def E_cell(x, L, a, N):
    # BKN energy -(1/N) sum_i sum_{j != i} s_i s_j f(|x_i-x_j|), images until f<1e-45
    K = int(mp.ceil(mp.mpf(104)**(1/a)/L)) + 2
    tot = mp.mpf(0)
    for i in range(N):
        for j in range(N):
            for k in range(-K, K+1):
                if i == j and k == 0:
                    continue
                tot += -((-1)**(i+j))*f(x[j] + k*L - x[i], a)
    return tot/N

print("\n(2) N=4, explicit strictly ordered competitor: + at 0, - at L/2-d, + at L/2, - at L/2+d")
for a in (mp.mpf("1.2"), mp.mpf("1.5"), mp.mpf(2)):
    for h in (mp.mpf("0.1"), mp.mpf("0.25"), mp.mpf("0.5")):
        L = 4*h
        U = [0, h, 2*h, 3*h]
        d = mp.mpf("1e-6")
        Xc = [0, L/2 - d, L/2, L/2 + d]
        EU, EX = E_cell(U, L, a, 4), E_cell(Xc, L, a, 4)
        print(f"alpha={float(a)} h={float(h)}: E(U)={mp.nstr(EU, 15)}  E(comp)={mp.nstr(EX, 15)}  "
              f"E(comp)-E(U)={mp.nstr(EX-EU, 6)}  check E(U)=1-T(h): {mp.nstr(EU-(1-T(h, a)), 3)}")

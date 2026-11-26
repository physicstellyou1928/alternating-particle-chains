"""Critic check 7 (mpmath, floating point): notes/first-instability claims, for f(r)=exp(-r^(1+delta)):
 (i)  all even periods: critical gap a_* (sup of gaps with a negative Hessian mode) satisfies a_*/sqrt(2 delta) -> 1,
      and the first unstable mode is acoustic (q -> 0), i.e. a_* = largest zero of B(0)=sum (-1)^{m+1} m^2 f''(ma);
 (ii) fixed N=4: lim a_{*,4}^2/delta = -2 x1 log x1/(1-x1) with x1=cos^2(pi/4)=1/2, i.e. 2 log 2.
D(q) = sum_{m>=1} (-1)^{m+1} f''(ma) (1-cos(mq)),  B(q)=D(q)/(1-cos q).
"""
import mpmath as mp
mp.mp.dps = 40

def fpp(r, p):
    return (p*p*r**(2*p-2) - p*(p-1)*r**(p-2))*mp.e**(-r**p)

def mmax(a, p):
    return int(mp.ceil((mp.mpf(110))**(1/p)/a)) + 5

def B0(a, p):
    return mp.fsum(((-1)**(m+1))*m*m*fpp(m*a, p) for m in range(1, mmax(a, p)))

def D(q, a, p):
    return mp.fsum(((-1)**(m+1))*fpp(m*a, p)*(1-mp.cos(m*q)) for m in range(1, mmax(a, p)))

def largest_root(F, lo, hi, n=60):
    # scan from hi down, return the largest sign change bracket refined by bisection
    xs = [hi*(lo/hi)**(mp.mpf(k)/n) for k in range(n+1)]
    vals = [F(x) for x in xs]
    for k in range(n):
        if vals[k]*vals[k+1] < 0:
            return mp.findroot(F, (xs[k+1], xs[k]), solver="bisect", tol=mp.mpf(10)**-25)
    return None

for delta in (mp.mpf("0.02"), mp.mpf("0.005"), mp.mpf("0.00125")):
    p = 1 + delta
    a_s = largest_root(lambda a: B0(a, p), mp.sqrt(2*delta)/4, 4)
    a4 = largest_root(lambda a: D(mp.pi/2, a, p), mp.sqrt(2*delta)/4, 4)
    # mode scan just above a_s: is every B(q) > 0 ?  and just below: B(0) < 0
    above = a_s*mp.mpf("1.02")
    minB = min(D(q, above, p)/(1-mp.cos(q)) for q in [mp.pi*k/40 for k in range(1, 41)])
    print(f"delta={float(delta)}: a_*={mp.nstr(a_s, 10)}  a_*/sqrt(2delta)={mp.nstr(a_s/mp.sqrt(2*delta), 8)}  "
          f"min_q B(q) at 1.02 a_* = {mp.nstr(minB, 4)}  B0(0.98a_*)={mp.nstr(B0(a_s*mp.mpf('0.98'), p), 4)} | "
          f"N=4: a_*4^2/delta={mp.nstr(a4**2/delta, 8)} (claimed limit 2log2={mp.nstr(2*mp.log(2), 8)})")

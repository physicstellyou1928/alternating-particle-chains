#!/usr/bin/env python3
"""Symbolic (sympy) re-derivation of the proof steps of Theorem 3 (exponential kernels).

Checks (all exact symbolic unless stated):
 (a) periodized kernel K(t)=sum_n exp(-k|t+nL|) has closed form cosh(k(t-L/2))/sinh(kL/2) on [0,L];
     -K''+k^2K=0 on (0,L) and derivative jump K'(0+)-K'(L-) = -2k  =>  (-d^2+k^2)K = 2k delta.
 (b) per-gap minimum of (1/(2k)) int_0^d (u'^2+k^2u^2) with u(0)=v,u(d)=w
     equals (1/4)[tanh(kd/2)(v+w)^2 + coth(kd/2)(v-w)^2]   (ODE solved by sympy dsolve)
 (c) sup_{v,w} { s(v-w) - gapmin(v,w) } = tanh(kd/2) for s=+-1, attained at v=-w=s*tanh(kd/2)
 (d) splitting: 2 sum_i s_i u_i == sum_i s_i (u_i - u_{i+1}) cyclically, s_i=(-1)^i, N even (N=2..10),
     and FAILS for odd N (sanity: shows where evenness is used)
 (e) uniform: 1 + 2 sum_{m>=1} (-q)^m = (1-q)/(1+q) = tanh(k l/2), q=exp(-k l)
 (f) Laplace: Gamma(p)^{-1} int_0^oo exp(-k r) k^{p-1} dk = r^{-p}  and
     Gamma(p)^{-1} int_0^oo (1-tanh(k l/2)) k^{p-1} dk = 2 l^{-p} eta(p)  (sympy for p symbolic where possible,
     mpmath quad numerically for p in a list)
 (g) chain-stability identity sum_i (t_i - p_i) = (1/4) sum_i t_i Delta_i^2 as an exact rational-function
     identity in q_0..q_{N-1} for N=2,4,6 (p_i from the closed periodic geometric sum), plus the
     recurrence p_i + q_i p_{i+1} = 1 - q_i and p_i + p_{i+1} = t_i (2 - Delta_i).
"""
import sympy as sp
import mpmath as mp
import time

T0 = time.time()
k, L, d, t, v, w, r, l = sp.symbols('kappa L d t v w r ell', positive=True)
ok_all = True

def report(name, ok):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {name}")

# (a) periodized kernel
Kc = sp.cosh(k*(t - L/2))/sp.sinh(k*L/2)
# closed geometric series for 0<t<L: sum_{n>=0} e^{-k(t+nL)} + sum_{n>=1} e^{-k(nL-t)}
geo = sp.exp(-k*t)/(1 - sp.exp(-k*L)) + sp.exp(-k*(L - t))/(1 - sp.exp(-k*L))
report("(a) closed form of periodized exp kernel", sp.simplify((Kc - geo).rewrite(sp.exp)) == 0)
report("(a) -K''+k^2 K = 0 on (0,L)", sp.simplify(-sp.diff(Kc, t, 2) + k**2*Kc) == 0)
jump = sp.simplify(sp.diff(Kc, t).subs(t, 0) - sp.diff(Kc, t).subs(t, L))
report(f"(a) K'(0+)-K'(L-) = {jump}  (should be -2*kappa)", sp.simplify(jump + 2*k) == 0)
# numeric spot check of closed form against brute-force image sum
mp.mp.dps = 30
kk, LL, tt = mp.mpf('0.7'), mp.mpf('3.3'), mp.mpf('1.1')
brute = mp.nsum(lambda n: mp.exp(-kk*abs(tt + n*LL)), [-mp.inf, mp.inf])
closed = mp.cosh(kk*(tt - LL/2))/mp.sinh(kk*LL/2)
report(f"(a) numeric image sum vs closed form, diff={mp.nstr(brute-closed,3)}", abs(brute - closed) < mp.mpf(10)**-25)

# (b) per-gap minimum by solving the ODE
u = sp.Function('u')
sol = sp.dsolve(sp.Eq(u(t).diff(t, 2), k**2*u(t)), u(t), ics={u(0): v, u(d): w}).rhs
pen = sp.integrate(sp.expand((sp.diff(sol, t)**2 + k**2*sol**2)/(2*k)), (t, 0, d), conds='none')
# independent route: integration by parts, (1/2k)[u u']_0^d since u''=k^2 u
pen_ibp = (sol*sp.diff(sol, t)).subs(t, d)/(2*k) - (sol*sp.diff(sol, t)).subs(t, 0)/(2*k)
claimed = sp.Rational(1, 4)*(sp.tanh(k*d/2)*(v + w)**2 + sp.coth(k*d/2)*(v - w)**2)
Ez = sp.symbols('Ez', positive=True)
def in_E(expr):
    return sp.cancel(sp.expand(sp.simplify(expr.rewrite(sp.exp))).subs(sp.exp(d*k), Ez).subs(sp.exp(-d*k), 1/Ez))
diffb = sp.simplify(in_E(pen - claimed))
diffb2 = sp.simplify(in_E(pen_ibp - claimed))
print('    (b) residual via integration by parts:', diffb2)
diffb = diffb if diffb2 != 0 else diffb2
report(f"(b) per-gap minimum formula (residual simplifies to {diffb})", diffb == 0)
# check it is the minimum: Euler-Lagrange + convexity => any other admissible u is larger; numeric spot check
pen_f = sp.lambdify((k, d, v, w), pen, 'mpmath')
cl_f = sp.lambdify((k, d, v, w), claimed, 'mpmath')
for args in [(0.3, 2.0, 1.0, -0.5), (5.0, 0.01, 0.2, 0.3), (0.05, 7.0, -1.0, -1.0)]:
    a = [mp.mpf(x) for x in args]
    # compare against a perturbed path u = sol + eps*sin(pi t/d)
    kk_, dd_, vv_, ww_ = a
    solf = sp.lambdify((t, k, d, v, w), sol, 'mpmath')
    eps = mp.mpf('0.1')
    def F(tt_):
        return solf(tt_, kk_, dd_, vv_, ww_) + eps*mp.sin(mp.pi*tt_/dd_)
    def Fp(tt_):
        return mp.diff(F, tt_)
    J = mp.quad(lambda tt_: (Fp(tt_)**2 + kk_**2*F(tt_)**2)/(2*kk_), [0, dd_])
    report(f"(b) minimality spot check args={args}: J(pert)-min = {mp.nstr(J - cl_f(*a), 6)} > 0, |pen-claimed|={mp.nstr(abs(pen_f(*a)-cl_f(*a)),3)}",
           J > cl_f(*a) and abs(pen_f(*a) - cl_f(*a)) < mp.mpf(10)**-20)

# (c) per-gap maximisation
tau = sp.symbols('tau', positive=True)  # tau = tanh(kd/2) in (0,1); coth = 1/tau
v, w = sp.symbols('v w', real=True)   # endpoint values may have any sign
for s in (1, -1):
    G = s*(v - w) - sp.Rational(1, 4)*(tau*(v + w)**2 + (v - w)**2/tau)
    crit = sp.solve([sp.diff(G, v), sp.diff(G, w)], [v, w], dict=True)
    val = sp.simplify(G.subs(crit[0]))
    report(f"(c) s={s}: critical point {crit[0]}, sup value = {val} (should be tau=tanh(kd/2))", sp.simplify(val - tau) == 0)
    # concavity: Hessian of G negative definite
    HG = sp.hessian(G, (v, w))
    report(f"(c) s={s}: Hessian of gap functional negative definite (det={sp.simplify(HG.det())}, trace={sp.simplify(HG.trace())})",
           sp.simplify(HG.det()) == 1 and sp.simplify(HG.trace() + (tau + 1/tau)) == 0)
# Hessian negative definite (concave): eigenvalues -tanh/2, -coth/2 in (v+w),(v-w)

# (d) splitting of linear term
for N in range(2, 12):
    us = sp.symbols(f'u0:{N}')
    s_ = [(-1)**i for i in range(N)]
    lhs = 2*sum(s_[i]*us[i] for i in range(N))
    rhs = sum(s_[i]*(us[i] - us[(i + 1) % N]) for i in range(N))
    good = sp.expand(lhs - rhs) == 0
    if N % 2 == 0:
        report(f"(d) splitting identity N={N}", good)
    else:
        print(f"    (d) N={N} (odd): identity holds? {good}  (expected False: evenness needed)")

# (e) uniform energy
q = sp.symbols('q', positive=True)
m = sp.symbols('m', integer=True, positive=True)
S = 1 + 2*sp.summation((-q)**m, (m, 1, sp.oo))
S = sp.piecewise_fold(S)
S = sp.simplify(S.args[0][0]) if isinstance(S, sp.Piecewise) else sp.simplify(S)   # branch q<1
report(f"(e) 1+2 sum (-q)^m = {sp.simplify(S)} equals tanh(k l/2) at q=e^(-k l)",
       sp.simplify((S.subs(q, sp.exp(-k*l)) - sp.tanh(k*l/2)).rewrite(sp.exp)) == 0)

# (f) Laplace representation and uniform Riesz energy
p = sp.symbols('p', positive=True)
lap = sp.integrate(sp.exp(-k*r)*k**(p - 1), (k, 0, sp.oo), conds='none')/sp.gamma(p)
report(f"(f) Laplace transform gives {sp.simplify(lap)}", sp.simplify(lap - r**(-p)) == 0)
mp.mp.dps = 30
for pv in ['0.1', '0.3', '0.5', '0.65', '1', '2', '6']:
    pv = mp.mpf(pv)
    for lv in [mp.mpf('0.37'), mp.mpf(1), mp.mpf('4.5')]:
        # substitute kappa = x^(1/p) so that kappa^(p-1) dkappa = dx/p (removes the endpoint singularity)
        g = lambda x: 2/(1 + mp.exp(x**(1/pv)*lv))   # = 1 - tanh(kappa l/2), overflow-safe
        I = mp.quad(g, [0, mp.mpf('0.5'), 1, 2, 4, mp.inf])/(pv*mp.gamma(pv))
        target = 2*lv**(-pv)*mp.altzeta(pv)
        ok = abs(I - target) < mp.mpf(10)**-18*max(1, abs(target))
        if not ok:
            print("   ", pv, lv, I, target)
        ok_all &= ok
print("[OK] (f) Gamma(p)^-1 int (1-tanh(k l/2)) k^(p-1) dk = 2 l^-p eta(p) for p in {0.1,...,6}, l in {0.37,1,4.5} (mpmath quad, 1e-18)" if ok_all else "[FAIL] (f) uniform Riesz")

# (g) chain-stability identity, exact rational functions
def note_identity(N):
    qs = sp.symbols(f'q0:{N}', positive=True)
    P = sp.prod(qs)
    ps = []
    for i in range(N):
        Rsum = 0
        prod = 1
        for mm in range(1, N + 1):
            prod = prod*qs[(i + mm - 1) % N]
            Rsum += (-1)**mm*prod
        ps.append(1 + 2*Rsum/(1 - P))
    ts = [(1 - qq)/(1 + qq) for qq in qs]
    rec = all(sp.simplify(ps[i] + qs[i]*ps[(i + 1) % N] - (1 - qs[i])) == 0 for i in range(N))
    Del = [ps[i] - ps[(i + 1) % N] for i in range(N)]
    pair = all(sp.simplify(ps[i] + ps[(i + 1) % N] - ts[i]*(2 - Del[i])) == 0 for i in range(N))
    ident = sp.cancel(sp.together(sum(ts[i] - ps[i] for i in range(N)) - sp.Rational(1, 4)*sum(ts[i]*Del[i]**2 for i in range(N))))
    return rec, pair, ident == 0

for N in (2, 4, 6):
    t1 = time.time()
    rec, pair, ident = note_identity(N)
    report(f"(g) N={N}: recurrence {rec}, pair relation {pair}, identity sum(t-p)=1/4 sum t Delta^2 exact: {ident}  ({time.time()-t1:.1f}s)",
           rec and pair and ident)

print("ALL OK" if ok_all else "SOME CHECK FAILED", f"  total {time.time()-T0:.1f}s")

#!/usr/bin/env python3
"""Random-cell stress test for alternating Riesz chains, f(r) = r^{-p}, p in {0.1,0.3,0.5,0.65,1,2,6}.

For every cell:   E(X)  (pairing / ordered-direction convention, Hurwitz block sums)
                  B_R(X) = 2 eta(p) (1/N) sum_i d_i^{-p}      (Laplace mixture of the per-kappa bound 1 - mean tanh)
                  E(U)  = 2 eta(p) ell^{-p}
 check  E(X) >= B_R(X) >= E(U).
Float64 Euler-Maclaurin screen; every cell whose relative slack is < 1e-3 (and a 5% random audit sample)
is recomputed with mpmath Hurwitz zeta at 40 digits [s5c: accurate-distance float routine, recheck threshold 5e-2], and the mp values are used for the verdict.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mpmath as mp
from chainlib import random_gaps, riesz_energy_np_acc as riesz_energy_np, riesz_energy_mp

mp.mp.dps = 40
NCELL = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
PS = ['0.1', '0.3', '0.5', '0.65', '1', '2', '6']
rng = np.random.default_rng(314159)
T0 = time.time()
res = {}
total_viol = 0
for ps in PS:
    p = float(ps); pm = mp.mpf(ps)
    eta = float(mp.altzeta(pm)); etam = mp.altzeta(pm)
    st = dict(n=0, n_mp=0, viol1=0, viol2=0, min_rel1=np.inf, min_rel2=np.inf, min_rel_tot=np.inf,
              arg1=None, arg2=None, argt=None, audit_maxrel=0.0)
    for c in range(NCELL):
        N = 2 * int(rng.integers(1, 11))
        g, mode = random_gaps(rng, N)
        ell = 10 ** rng.uniform(-1, 1)
        gaps = g * ell
        EF = riesz_energy_np(gaps, p)
        BR = 2 * eta * np.mean(gaps ** (-p))
        EU = 2 * eta * (gaps.sum() / N) ** (-p)
        rel1 = (EF - BR) / BR; rel2 = (BR - EU) / EU
        use_mp = (rel1 < 5e-2) or (rel2 < 5e-2) or (rng.random() < 0.05) or not np.isfinite(EF)
        if use_mp:
            gm = [mp.mpf(z) for z in gaps]
            Em = riesz_energy_mp(gm, pm)
            BRm = 2 * etam * mp.fsum(z ** (-pm) for z in gm) / N
            EUm = 2 * etam * (mp.fsum(gm) / N) ** (-pm)
            st['audit_maxrel'] = max(st['audit_maxrel'], float(abs(Em - EF) / abs(Em)) if np.isfinite(EF) else np.inf)
            r1 = (Em - BRm) / BRm; r2 = (BRm - EUm) / EUm; rt = (Em - EUm) / EUm
            noise = mp.mpf(10) ** -32
            if r1 < -noise: st['viol1'] += 1
            if r2 < -noise: st['viol2'] += 1
            rel1, rel2, relt = float(r1), float(r2), float(rt)
            st['n_mp'] += 1
        else:
            relt = (EF - EU) / EU
            if rel1 < 0: st['viol1'] += 1
            if rel2 < 0: st['viol2'] += 1
        if rel1 < st['min_rel1']: st['min_rel1'] = rel1; st['arg1'] = (N, mode, round(float(ell), 4))
        if rel2 < st['min_rel2']: st['min_rel2'] = rel2; st['arg2'] = (N, mode, round(float(ell), 4))
        if relt < st['min_rel_tot']: st['min_rel_tot'] = relt; st['argt'] = (N, mode, round(float(ell), 4))
        st['n'] += 1
    total_viol += st['viol1'] + st['viol2']
    res[ps] = st
    print(f"p={ps:5s} cells={st['n']} (mp-rechecked {st['n_mp']})  violations E<B_R: {st['viol1']}  B_R<E(U): {st['viol2']}")
    print(f"     min (E-B_R)/B_R = {st['min_rel1']:.3e} at {st['arg1']};  min (B_R-EU)/EU = {st['min_rel2']:.3e} at {st['arg2']};  min (E-EU)/EU = {st['min_rel_tot']:.3e} at {st['argt']}")
    print(f"     float-vs-mp max rel discrepancy on rechecked cells: {st['audit_maxrel']:.2e}   ({time.time()-T0:.0f}s)")
    sys.stdout.flush()
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's5c_summary.json'), 'w'), indent=1, default=str)
print("TOTAL VIOLATIONS:", total_viol, f"  time {time.time()-T0:.0f}s")

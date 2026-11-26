#!/usr/bin/env python3
"""Stress test of the exponential-kernel bound (Theorem 3, eq. (2)) and of the chain-stability identity.

For kappa in {0.05, 0.3, 1, 3, 10}, >= 2000 random strictly ordered cells per kappa with N in {2,4,...,20}
and mean spacing ell log-uniform in [0.01, 50]:
   E  = 1 - Q/N                     (closed periodized kernel, mpmath 50 digits)
   B1 = 1 - (1/N) sum tanh(kappa d_i/2)
   EU = 1 - tanh(kappa ell/2)
 verify E >= B1 >= EU; record minimal slacks (absolute and relative).
 Also (task 3): sum_i (t_i - p_i) == (1/4) sum_i t_i Delta_i^2, with p_i from the closed geometric form,
 and E == 1 - mean(p_i)  (consistency of the note's energy formula with the paper's).
 Float brute-force image sums (literal definition) cross-check E on a subset.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mpmath as mp
from chainlib import random_gaps, exp_energy_mp, exp_p_values_mp, exp_energy_brute_np, exp_energy_direct_mp

mp.mp.dps = 50
rng = np.random.default_rng(7)
KAPPAS = [0.05, 0.3, 1.0, 3.0, 10.0]
NCELL = int(sys.argv[1]) if len(sys.argv) > 1 else 2200
T0 = time.time()
summary = {}
glob_fail = 0
for kappa in KAPPAS:
    kap = mp.mpf(kappa)
    st = dict(n=0, neg1=0, neg2=0, min_s1=None, min_s2=None, min_rel1=None, min_rel2=None,
              max_ident_rel=mp.mpf(0), max_Ep_diff=mp.mpf(0), brute_n=0, brute_maxdiff=0.0,
              arg_s1=None, arg_s2=None, min_total=None, modes={})
    for c in range(NCELL):
        N = 2 * int(rng.integers(1, 11))
        g, mode = random_gaps(rng, N)
        ell = 10 ** rng.uniform(-2, np.log10(50))
        dmax = float(np.max(g)) * ell
        need = 40 + int(np.ceil(0.4343 * kappa * dmax * 1.05))
        dps = min(need, 600)
        for attempt in range(3):
            mp.mp.dps = dps
            gaps = [mp.mpf(z) * mp.mpf(ell) for z in g]
            L = mp.fsum(gaps); ellm = L / N
            E = exp_energy_direct_mp(gaps, kap)                     # literal definition, no 1-Q/N cancellation
            B1 = mp.fsum(2 / (1 + mp.exp(kap * z)) for z in gaps) / N   # = 1 - mean tanh(k d/2)
            EU = 2 / (1 + mp.exp(kap * ellm))                         # = 1 - tanh(k ell/2)
            tks = [mp.tanh(kap * z / 2) for z in gaps]
            s1 = E - B1; s2 = B1 - EU
            noise = mp.mpf(10) ** (-dps + 8) * max(abs(E), abs(B1))
            if (s1 > noise or s1 == 0 and False) and s2 > mp.mpf(10) ** (-dps + 8) * abs(B1):
                break
            if dps >= 3000:
                break
            dps = min(dps * 3, 3000)
        if not (s1 > noise and s2 > mp.mpf(10) ** (-dps + 8) * abs(B1)):
            st['unresolved'] = st.get('unresolved', 0) + 1
            st.setdefault('unresolved_examples', []).append((N, mode, float(ell), mp.nstr(s1, 5), mp.nstr(s2, 5), dps))
        st['max_dps'] = max(st.get('max_dps', 0), dps)
        # compare with the paper's 1 - Q/N representation (only meaningful where no catastrophic cancellation)
        EQ, Q, _ = exp_energy_mp(gaps, kap)
        if abs(E) > mp.mpf(10) ** (-dps + 20):
            st['max_rel_EQ_vs_direct'] = max(st.get('max_rel_EQ_vs_direct', mp.mpf(0)), abs(EQ - E) / abs(E))
        scale = max(abs(E - EU), mp.mpf(10) ** -45)
        rel1 = s1 / abs(E); rel2 = s2 / abs(EU)
        if s1 < -noise:
            st['neg1'] += 1
        if s2 < -mp.mpf(10) ** (-dps + 8) * abs(B1):
            st['neg2'] += 1
        if st['min_s1'] is None or s1 < st['min_s1']:
            st['min_s1'] = s1; st['arg_s1'] = (N, mode, float(ell), [float(z) for z in gaps][:6])
        if st['min_s2'] is None or s2 < st['min_s2']:
            st['min_s2'] = s2; st['arg_s2'] = (N, mode, float(ell), [float(z) for z in gaps][:6])
        tot = E - EU
        if st['min_total'] is None or tot < st['min_total']:
            st['min_total'] = tot
        if st['min_rel1'] is None or rel1 < st['min_rel1']:
            st['min_rel1'] = rel1; st['arg_rel1'] = (N, mode, float(ell))
        if st['min_rel2'] is None or rel2 < st['min_rel2']:
            st['min_rel2'] = rel2; st['arg_rel2'] = (N, mode, float(ell))
        # chain-stability identity
        ps = exp_p_values_mp(gaps, kap)
        Dl = [ps[i] - ps[(i + 1) % N] for i in range(N)]
        lhs = mp.fsum(tks[i] - ps[i] for i in range(N))
        rhs = mp.fsum(tks[i] * Dl[i] ** 2 for i in range(N)) / 4
        idrel = abs(lhs - rhs) / max(abs(rhs), abs(lhs), mp.mpf(10) ** -300)
        if abs(rhs) > mp.mpf(10) ** (-dps + 25):   # relative error where rhs is resolvable at this precision
            st['max_ident_rel'] = max(st['max_ident_rel'], idrel)
            st['ident_n'] = st.get('ident_n', 0) + 1
        st['max_ident_abs'] = max(st.get('max_ident_abs', mp.mpf(0)), abs(lhs - rhs))
        Ep = 1 - mp.fsum(ps) / N
        st['max_Ep_diff'] = max(st['max_Ep_diff'], abs(Ep - E))   # absolute; 1-mean(p) cancels for dilute cells
        # also: identity-based slack should equal s1:  E - B1 = (1/(4N)) sum t Delta^2
        if abs(rhs) > mp.mpf(10) ** (-dps + 25):
            st['max_slack_vs_ident_rel'] = max(st.get('max_slack_vs_ident_rel', mp.mpf(0)), abs((E - B1) - rhs / N) / abs(rhs / N))
        # float brute force subset
        if c % 7 == 0:
            nimg = (-np.log(1e-18) / kappa) / float(L) * N
            if nimg < 2e5:
                Eb = exp_energy_brute_np([float(z) for z in gaps], kappa)
                st['brute_n'] += 1
                st['brute_maxdiff'] = max(st['brute_maxdiff'], abs(Eb - float(E)))
        st['modes'][mode] = st['modes'].get(mode, 0) + 1
        st['n'] += 1
    glob_fail += st['neg1'] + st['neg2']
    out = {k: (mp.nstr(v, 6) if isinstance(v, mp.mpf) else v) for k, v in st.items()}
    summary[kappa] = out
    print(f"kappa={kappa}: n={st['n']}  violations E<B1: {st['neg1']}  B1<EU: {st['neg2']}")
    print(f"   min(E-B1)={mp.nstr(st['min_s1'],6)} at N,mode,ell={st['arg_s1'][:3]}")
    print(f"   min(B1-EU)={mp.nstr(st['min_s2'],6)} at N,mode,ell={st['arg_s2'][:3]}")
    print(f"   min(E-EU)={mp.nstr(st['min_total'],6)}   min rel (E-B1)/E={mp.nstr(st['min_rel1'],6)}  min rel (B1-EU)/EU={mp.nstr(st['min_rel2'],6)}")
    print(f"   identity sum(t-p)=1/4 sum t Delta^2: max rel err {mp.nstr(st['max_ident_rel'],4)} over {st.get('ident_n',0)} resolvable cells, max abs err {mp.nstr(st.get('max_ident_abs',0),4)};  rel |(E-B1) - (1/4N) sum t Delta^2| max {mp.nstr(st.get('max_slack_vs_ident_rel',0),4)};  |E_direct - (1-mean p)| max {mp.nstr(st['max_Ep_diff'],4)}")
    print(f"   float brute-force cross-check on {st['brute_n']} cells: max |diff| = {st['brute_maxdiff']:.3e}")
    print(f"   min rel (E-B1)/E attained at {st.get('arg_rel1')};  min rel (B1-EU)/EU at {st.get('arg_rel2')}")
    print(f"   max rel |E_(1-Q/N) - E_direct|/E = {mp.nstr(st.get('max_rel_EQ_vs_direct', 0), 4)};  max dps used {st.get('max_dps')};  unresolved (slack below working precision): {st.get('unresolved', 0)} {st.get('unresolved_examples', [])[:5]}")
    print(f"   modes: {st['modes']}   ({time.time()-T0:.1f}s)")
    sys.stdout.flush()

json.dump(summary, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's3_summary.json'), 'w'), indent=1, default=str)
print("TOTAL VIOLATIONS:", glob_fail, f"  total time {time.time()-T0:.1f}s")

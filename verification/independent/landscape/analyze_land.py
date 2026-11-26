import json, sys, os
D = os.path.dirname(os.path.abspath(__file__))
res = {}
for f in sys.argv[1:]:
    res.update(json.load(open(os.path.join(D, f))))
crit = json.load(open(os.path.join(D, 'crit.json')))
Ns = sorted(set(v['N'] for v in res.values()))
print('N | b_ins(N) | last grid b with delta<-1e-12 | first grid b without | max|Emin-Eins| where delta<0 | any delta<-1e-12 above b_ins? | separated non-U minima found (b>0.15)? | min #zero gaps etc')
for N in Ns:
    recs = sorted([v for v in res.values() if v['N'] == N], key=lambda r: r['b'])
    bins = float(crit['insertion_thresholds'][str(N)]['b_ins'])
    beats = [r for r in recs if r['delta'] < -1e-12]
    lo = max(r['b'] for r in beats)
    hi = min(r['b'] for r in recs if r['b'] > lo)
    dev = max(abs(r['Emin_minus_Eins']) for r in beats)
    above = [r['b'] for r in recs if r['b'] > bins and r['delta'] < -1e-12]
    seps = [(r['b'], r['best_separated_delta']) for r in recs if r['best_separated_delta'] is not None and r['b'] > 0.15]
    print(N, f'{bins:.6f}', lo, hi, f'{dev:.2e}', above, seps[:5])
print()
print('Structure table (Delta = min E - E(U), M = # sites of equally spaced remainder, P = coincident pairs)')
for N in Ns:
    recs = sorted([v for v in res.values() if v['N'] == N], key=lambda r: r['b'])
    line = []
    for r in recs:
        if r['b'] in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.08, 1.2, 1.5, 1.75, 2.05, 2.3, 2.45, 2.47, 2.5, 3.0, 4.0, 5.0) or abs(r['b'] - 1.75) < 1e-9:
            z = r['best']['n_zero_gaps']
            line.append(f"b={r['b']}: D={r['delta']:+.4e} P={z} M={N-2*z}")
    print(f'N={N}:', '; '.join(line))
print()
# second-best structures above threshold: lowest non-U minimum relative to U
for N in Ns:
    recs = sorted([v for v in res.values() if v['N'] == N], key=lambda r: r['b'])
    out = []
    for r in recs:
        if r['b'] in (2.5, 3.0, 4.0, 5.0):
            out.append(f"b={r['b']}: nonU {r['best_nonU_delta']:+.4e} zeros={r['best_nonU']['n_zero_gaps']} gaps={r['best_nonU']['gaps'][:8]}")
    print(f'N={N}', ' | '.join(out))
# full dump of delta(b) per N for the report
tab = {}
for N in Ns:
    recs = sorted([v for v in res.values() if v['N'] == N], key=lambda r: r['b'])
    tab[N] = {r['b']: (r['delta'], r['best']['n_zero_gaps'], r['Emin_minus_Eins']) for r in recs}
bgrid = sorted(set(b for N in Ns for b in tab[N]))
print('\nb ' + ' '.join(f'N={N:>3}' for N in Ns))
for b in bgrid:
    print(f'{b:5.2f} ' + ' '.join((f"{tab[N][b][0]:+.3e}/{tab[N][b][1]}" if b in tab[N] else ' ' * 12) for N in Ns))

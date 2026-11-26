"""Per-N bisection for b*(N) = largest b at which some configuration beats U by > 1e-12.
usage: threshold.py LANDSCAPE.json OUT.json N1 [N2 ...]
Uses the grid results to bracket, then bisects with fresh global searches (continuation
starts from the bracketing minima + new random starts) at every midpoint."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from search import global_search, describe

land = json.load(open(sys.argv[1]))
outp = sys.argv[2]
Ns = [int(a) for a in sys.argv[3:]]
crit = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'crit.json')))
res = json.load(open(outp)) if os.path.exists(outp) else {}
rng = np.random.default_rng(777)
TOL = 1e-12
for N in Ns:
    recs = sorted([v for k, v in land.items() if v['N'] == N], key=lambda r: r['b'])
    beats = [r for r in recs if r['delta'] < -TOL]
    lo = max(r['b'] for r in beats)
    hi = min(r['b'] for r in recs if r['b'] > lo)
    above_ok = all(r['delta'] >= -TOL for r in recs if r['b'] > lo)
    carry = [np.array(g) for r in recs if r['b'] in (lo, hi) for g in r['carry']]
    t0 = time.time()
    hist = []
    best_lo = None
    for it in range(34):
        mid = 0.5 * (lo + hi)
        ch, EU, items = global_search(N, mid, rng, nrand=120, nhop=40, extra_starts=carry)
        d = items[0][0] - EU
        hist.append((mid, d))
        if d < -TOL:
            lo = mid
            carry = [x for _, x in items[:4]] + carry[:8]
            best_lo = describe(items[0][1])
        else:
            hi = mid
        if hi - lo < 1e-11:
            break
    bins = float(crit['insertion_thresholds'][str(N)]['b_ins']) if str(N) in crit['insertion_thresholds'] else None
    res[str(N)] = {'b_star': lo, 'b_star_upper': hi, 'all_grid_points_above_ok': above_ok,
                   'b_ins_coincident': bins, 'b_star_minus_b_ins': lo - bins if bins else None,
                   'b_loc_hessian': crit['hessian_thresholds'].get(str(N), {}).get('b_loc'),
                   'best_config_just_below': best_lo,
                   'n_bisect': len(hist), 'time_s': time.time() - t0}
    print(N, res[str(N)], flush=True)
    json.dump(res, open(outp, 'w'), indent=1)

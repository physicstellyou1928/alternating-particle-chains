"""Adversarial intensive search just above b_d and in [b_d, 4]: many more random starts."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from search import global_search, describe

D = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(31337)
out = {}
for N in [8, 12, 16, 20]:
    for b in [2.475, 2.6, 3.0, 3.6]:
        t0 = time.time()
        ch, EU, items = global_search(N, b, rng, nrand=3000, nhop=500)
        nonU = [(E, d) for E, d in items if np.abs(d - 1).max() > 1e-4]
        sep = [(E, d) for E, d in nonU if d.min() > 1e-6]
        out[f'{N}_{b}'] = {'N': N, 'b': b, 'delta': items[0][0] - EU, 'n_distinct': len(items),
                           'best_nonU_delta': nonU[0][0] - EU if nonU else None,
                           'best_nonU': describe(nonU[0][1]) if nonU else None,
                           'n_separated_nonU': len(sep),
                           'best_separated_nonU_delta': sep[0][0] - EU if sep else None, 'time_s': time.time() - t0}
        r = out[f'{N}_{b}']
        print(f"N={N} b={b}: min-E(U)={r['delta']:+.3e}, best non-U {r['best_nonU_delta']:+.4e} (zeros={r['best_nonU']['n_zero_gaps']}), "
              f"separated non-U endpoints={r['n_separated_nonU']} best={r['best_separated_nonU_delta']}, distinct={len(items)}, t={r['time_s']:.0f}s", flush=True)
        json.dump(out, open(os.path.join(D, 'intensive.json'), 'w'), indent=1)

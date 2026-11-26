"""Independent global cross-check with scipy differential evolution: x = N * sort(u), u in [0,1]^{N-1}
(x_0 = 0), covering all ordered configurations including coincidences; best member polished by SLSQP."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import differential_evolution
from chain import Chain
from search import local_min, describe

D = os.path.dirname(os.path.abspath(__file__))
land = json.load(open(os.path.join(D, 'land_all.json')))
out = {}
for N in [4, 6, 8, 10]:
    for b in [0.3, 1.0, 1.5, 2.0, 2.3, 2.47, 2.5, 3.0, 4.0]:
        ch = Chain(N, b)
        EU = ch.uniform_energy()

        def obj(u):
            x = np.concatenate([[0.0], np.sort(u) * N])
            return ch.energy_x(x)
        r = differential_evolution(obj, [(0, 1)] * (N - 1), popsize=40, maxiter=400, tol=1e-12, seed=N * 100 + int(b * 100),
                                   polish=False, init='sobol')
        x = np.concatenate([[0.0], np.sort(r.x) * N])
        d = np.diff(np.concatenate([x, [N]]))
        E, d2 = local_min(ch, d)
        key = f'{N}_{b}'
        lb = land.get(key)
        out[key] = {'N': N, 'b': b, 'DE_raw_delta': r.fun - EU, 'DE_polished_delta': E - EU, 'config': describe(d2),
                    'landscape_delta': lb['delta'] if lb else None}
        print(f"N={N} b={b}: DE raw {r.fun-EU:+.6e} polished {E-EU:+.6e}  landscape {lb['delta'] if lb else float('nan'):+.6e}  "
              f"zeros={out[key]['config']['n_zero_gaps']} gaps={out[key]['config']['gaps']}", flush=True)
json.dump(out, open(os.path.join(D, 'de_check.json'), 'w'), indent=1)

import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from search import global_search, describe

rng = np.random.default_rng(0)
for N, b in [(4, 0.25), (4, 1.0), (8, 1.5), (12, 2.0), (16, 2.2), (24, 2.3)]:
    t0 = time.time()
    ch, EU, items = global_search(N, b, rng, nrand=100, nhop=30)
    dt = time.time() - t0
    print(f'N={N} b={b} EU={EU:.12f} best={items[0][0]:.12f} delta={items[0][0]-EU:.3e} time={dt:.1f}s nmin={len(items)}')
    for E, d in items[:4]:
        print('   ', f'{E-EU:+.3e}', describe(d))

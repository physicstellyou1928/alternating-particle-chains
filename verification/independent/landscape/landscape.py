"""Global minimization landscape: for each N and b on a grid, multi-start SLSQP +
basin hopping over gap vectors; compare with E(U) and the coincident-insertion
energy E_ins(N,b) = min_M 1 - (M/N) V(sqrt(b) N/M).
usage: landscape.py OUT.json N1 [N2 ...] [--nrand R --nhop H]"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from search import global_search, describe, project_simplex
from chain import V_series

args = sys.argv[1:]
out = args[0]
nrand, nhop = 400, 150
Ns = []
custom_grid = None
i = 1
while i < len(args):
    if args[i] == '--nrand':
        nrand = int(args[i + 1]); i += 2
    elif args[i] == '--nhop':
        nhop = int(args[i + 1]); i += 2
    elif args[i] == '--grid':
        custom_grid = [float(x) for x in args[i + 1].split(',')]; i += 2
    else:
        Ns.append(int(args[i])); i += 1

grid = sorted(set([round(x, 4) for x in
                   list(np.arange(0.1, 1.0, 0.1)) + list(np.arange(1.0, 1.2001, 0.02)) +
                   list(np.arange(1.25, 2.3, 0.1)) + [2.3, 2.35, 2.4, 2.42, 2.44, 2.45, 2.46, 2.47, 2.48, 2.49, 2.5, 2.55, 2.6] +
                   list(np.arange(2.7, 3.81, 0.2)) + [3.9, 3.95, 4.0, 4.05, 4.1, 4.2, 4.5, 5.0]]))

if custom_grid:
    grid = custom_grid


def Vs(s):
    if s < 1:
        return math.sqrt(math.pi) / s * sum(math.exp(-(math.pi * (j + 0.5) / s) ** 2) for j in range(-12, 12))
    return V_series(s)


def E_ins(N, b):
    best = (1e9, None)
    for M in range(2, N, 2):
        e = 1 - (M / N) * Vs(math.sqrt(b) * N / M)
        if e < best[0]:
            best = (e, M)
    return best


res = {}
if os.path.exists(out):
    res = json.load(open(out))
rng = np.random.default_rng(12345)
for N in Ns:
    prev = []
    for b in grid:
        key = f'{N}_{b}'
        if key in res:
            prev = [np.array(g) for g in res[key]['carry']]
            continue
        t0 = time.time()
        ch, EU, items = global_search(N, float(b), rng, nrand=nrand, nhop=nhop, extra_starts=prev)
        Eb, db = items[0]
        eins, Mins = E_ins(N, float(b))
        sep = [(E, d) for E, d in items if d.min() > 1e-6 and np.abs(d - 1).max() > 1e-4]
        nonU = [(E, d) for E, d in items if np.abs(d - 1).max() > 1e-4]
        rec = {'N': N, 'b': b, 'EU': EU, 'Emin': Eb, 'delta': Eb - EU, 'best': describe(db),
               'E_ins': eins, 'M_ins': Mins, 'Emin_minus_Eins': Eb - eins,
               'best_nonU_delta': (nonU[0][0] - EU) if nonU else None,
               'best_nonU': describe(nonU[0][1]) if nonU else None,
               'best_separated_delta': (sep[0][0] - EU) if sep else None,
               'best_separated': describe(sep[0][1]) if sep else None,
               'n_distinct_minima': len(items),
               'top': [{'delta': E - EU, **describe(d)} for E, d in items[:5]],
               'time_s': time.time() - t0,
               'carry': [list(map(float, d)) for E, d in items[:6]]}
        res[key] = rec
        prev = [d for E, d in items[:6]]
        print(f"N={N:3d} b={b:5.3f} EU={EU:.10f} delta={Eb-EU:+.3e} Emin-Eins={Eb-eins:+.2e} "
              f"zeros={rec['best']['n_zero_gaps']} per={rec['best']['min_period']} "
              f"nonU={rec['best_nonU_delta'] if nonU else float('nan'):+.3e} sep={rec['best_separated_delta'] if sep else float('nan'):+.3e} "
              f"t={rec['time_s']:.1f}s", flush=True)
        json.dump(res, open(out, 'w'))

"""Large-N probes near and above b_d: local relaxations from many defect-type starts.
usage: defects.py OUT.json N1 [N2 ...]"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from search import local_min, describe, project_simplex, canonical
from chain import Chain, V_series

outp = sys.argv[1]
Ns = [int(a) for a in sys.argv[2:] if not a.startswith('bs=')]
bs = [2.40, 2.45, 2.47, 2.4742, 2.48, 2.5, 2.6, 2.8, 3.0, 3.5, 4.0]
for a in sys.argv[2:]:
    if a.startswith('bs='):
        bs = [float(x) for x in a[3:].split(',')]
rng = np.random.default_rng(2024)
res = json.load(open(outp)) if os.path.exists(outp) else {}


def insertion_start(N, P, delta, c, noise):
    M = N - 2 * P
    t = N / M
    slots = np.round(np.linspace(0, M, P, endpoint=False)).astype(int)
    g = []
    for j in range(M):
        if j in slots:
            g += [c * (t - delta), delta, (1 - c) * (t - delta)]
        else:
            g.append(t)
    g = np.array(g)
    g = g + noise * rng.standard_normal(N)
    return project_simplex(g, N)


def starts(N):
    S = []
    for P in (1, 2, 3):
        for delta in (0.0, 0.02, 0.1, 0.3):
            for c in (0.1, 0.3, 0.5):
                S.append(('ins', insertion_start(N, P, delta, c, 0.0)))
                S.append(('ins+noise', insertion_start(N, P, delta, c, 0.01)))
    for w in (3, 4, 6, 8, 12):
        for rep in range(6):
            g = np.ones(N)
            j0 = rng.integers(N)
            idx = [(j0 + k) % N for k in range(w)]
            g[idx] = rng.dirichlet(np.full(w, 0.4)) * w
            S.append((f'window{w}', g))
    for k in (1, 2, 3):
        for A in (0.3, 0.6, 0.9):
            S.append(('wave', np.ones(N) + A * np.cos(2 * np.pi * k * np.arange(N) / N)))
    for a in (0.5, 5.0, 30.0):
        for rep in range(6):
            S.append((f'dirichlet{a}', rng.dirichlet(np.full(N, a)) * N))
    # local triples / dimer domains
    for L in (4, 8, 16):
        g = np.ones(N)
        g[:L] = np.tile([0.2, 1.8], L // 2)
        S.append(('dimer-domain', project_simplex(g, N)))
    return S


for N in Ns:
    for b in bs:
        key = f'{N}_{b}'
        if key in res:
            continue
        t0 = time.time()
        ch = Chain(N, b)
        EU = ch.uniform_energy()
        Vs = lambda s: V_series(s)
        Eins = min(1 - (M / N) * Vs(math.sqrt(b) * N / M) for M in range(max(2, N - 12), N, 2))
        found = {}
        for lab, s in starts(N):
            E, d = local_min(ch, s)
            k = canonical(d, 4)
            if k not in found or E < found[k][0]:
                found[k] = (E, d, lab)
        items = sorted(found.values(), key=lambda x: x[0])
        nonU = [x for x in items if np.abs(x[1] - 1).max() > 1e-4]
        sep = [x for x in nonU if x[1].min() > 1e-6]
        rec = {'N': N, 'b': b, 'EU': EU, 'best_delta': items[0][0] - EU, 'best': describe(items[0][1]),
               'E_ins_best_minus_EU': Eins - EU,
               'best_nonU_delta': nonU[0][0] - EU if nonU else None, 'best_nonU_from': nonU[0][2] if nonU else None,
               'best_nonU': describe(nonU[0][1]) if nonU else None,
               'best_separated_nonU_delta': sep[0][0] - EU if sep else None,
               'best_separated_nonU': describe(sep[0][1]) if sep else None,
               'n_distinct': len(items), 'time_s': time.time() - t0}
        res[key] = rec
        print(f"N={N} b={b} best_delta={rec['best_delta']:+.3e} Eins-EU={Eins-EU:+.3e} nonU={rec['best_nonU_delta']} "
              f"(from {rec['best_nonU_from']}, zeros={rec['best_nonU']['n_zero_gaps'] if nonU else None}) "
              f"sep={rec['best_separated_nonU_delta']} ndist={len(items)} t={rec['time_s']:.0f}s", flush=True)
        json.dump(res, open(outp, 'w'), indent=1)

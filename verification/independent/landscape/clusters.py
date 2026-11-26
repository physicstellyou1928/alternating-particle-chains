"""Cluster-level description of the best configurations stored in the landscape JSON:
groups particles at (numerically) the same position, reports neutral clusters (invisible
coincident +- groups) and charged clusters (net charge +-1) with their spacings."""
import json, sys, os
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(D, sys.argv[1])))


def clusters(d, tol=1e-7):
    d = np.asarray(d); N = len(d)
    # start at an index whose preceding gap is non-zero
    start = next(i for i in range(N) if d[i - 1] > tol)
    cl = []; cur = [start]; pos = 0.0; cpos = [0.0]
    i = start
    for step in range(N - 1):
        pos += d[i]
        j = (i + 1) % N
        if d[i] > tol:
            cl.append(cur); cur = [j]; cpos.append(pos)
        else:
            cur.append(j)
        i = j
    cl.append(cur)
    out = []
    for c, p in zip(cl, cpos):
        q = sum((-1) ** k for k in c)
        out.append((len(c), q, p))
    return out


summary = {}
for key, r in sorted(res.items(), key=lambda kv: (kv[1]['N'], kv[1]['b'])):
    d = np.array(r['carry'][0])
    cl = clusters(d)
    charged = [(n, q, p) for n, q, p in cl if q != 0]
    neutral = [(n, q, p) for n, q, p in cl if q == 0]
    ps = np.array([p for _, _, p in charged])
    if len(ps) >= 2:
        sp = np.diff(np.concatenate([ps, [ps[0] + r['N']]]))
        sp_min, sp_max = float(sp.min()), float(sp.max())
    else:
        sp_min = sp_max = float(r['N'])
    sizes = sorted(n for n, _, _ in cl if n > 1)
    alt = all(charged[k][1] == -charged[k - 1][1] for k in range(len(charged)))
    summary[key] = {'N': r['N'], 'b': r['b'], 'delta': r['delta'], 'M_eff': len(charged), 'n_neutral_clusters': len(neutral),
                    'cluster_sizes_gt1': sizes, 'charged_spacing_min': sp_min, 'charged_spacing_max': sp_max, 'alternating': alt}
    if r['delta'] < -1e-12 and r['b'] in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.08, 1.2, 1.5, 2.05, 2.15, 2.25):
        print(f"N={r['N']:2d} b={r['b']:4.2f} delta={r['delta']:+.4e} charged sites M={len(charged):2d} spacing [{sp_min:.6f},{sp_max:.6f}] "
              f"(N/M={r['N']/max(len(charged),1):.6f}) neutral clusters={len(neutral)} multi-particle cluster sizes={sizes} alternating={alt}")
json.dump(summary, open(os.path.join(D, 'clusters.json'), 'w'), indent=1)
# check: in every record with delta < -1e-12, are charged clusters equally spaced (spacing N/M) and alternating?
bad = [k for k, s in summary.items() if s['delta'] < -1e-12 and (s['charged_spacing_max'] - s['charged_spacing_min'] > 1e-5 or not s['alternating'])]
print('records with delta<-1e-12 whose charged clusters are NOT equally spaced/alternating:', bad)

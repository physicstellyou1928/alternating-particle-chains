"""First-order cost of opening a coincident +- pair placed at c inside a lattice gap (0,t) of an
alternating lattice of spacing t: dE/d(delta) = -(2/N) phi'(c), phi(y) = sum_j (-1)^j f(y - j t).
Checks numerically that phi' < 0 on (0,t) for b in [0.05, 6], t in [1, 8] (grid), i.e. coincident
pairs in the minimizers are strict first-order boundary minima (opening raises the energy).
Also reports the asymptotic rate of b_d - b_ins(N) vs 2 b_d / N."""
import math, json, os
import numpy as np

worst = -1e9; worst_at = None
for b in np.linspace(0.05, 6, 120):
    for t in np.linspace(1.0, 8.0, 141):
        y = np.linspace(1e-6, t - 1e-6, 401)
        J = int(math.ceil(8 / (math.sqrt(b) * t))) + 3
        j = np.arange(-J, J + 2)
        sgn = (-1.0) ** j
        z = y[:, None] - j[None, :] * t
        dphi = (sgn[None, :] * (-2 * b * z) * np.exp(-b * z * z)).sum(axis=1)
        # normalize by the scale of phi to see sign robustly
        m = dphi.max()
        if m > worst:
            worst, worst_at = m, (b, t, y[dphi.argmax()])
print('max over grid of phi\'(y) on (0,t):', worst, 'at (b,t,y)=', worst_at)
D = os.path.dirname(os.path.abspath(__file__))
crit = json.load(open(os.path.join(D, 'crit.json')))
bd = float(crit['b_d'])
for N, r in sorted(crit['insertion_thresholds'].items(), key=lambda kv: int(kv[0])):
    N = int(N); bi = float(r['b_ins'])
    print(f'N={N:5d} b_ins={bi:.10f}  b_d-b_ins={bd-bi:.6e}  N*(b_d-b_ins)={(bd-bi)*N:.4f}  (2 b_d = {2*bd:.4f})')

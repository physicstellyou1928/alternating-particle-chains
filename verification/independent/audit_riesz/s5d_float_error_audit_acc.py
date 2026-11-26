#!/usr/bin/env python3
"""Audit of the float64 screen used in s5: on extreme cells, compare float vs mpmath (40 digits) Riesz energies
and record the ratio |E_float - E_mp| / (E_mp - B_R) and / (B_R - E_U).  If the max ratio is << 1 then a float
verdict 'slack > 1e-3 relative' cannot be a sign error."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mpmath as mp
from chainlib import random_gaps, riesz_energy_np_acc as riesz_energy_np, riesz_energy_mp

mp.mp.dps = 40
rng = np.random.default_rng(4242)
NC = int(sys.argv[1]) if len(sys.argv) > 1 else 150
EXTREME = ['tiny_gap', 'one_big_gap', 'two_scale', 'clustered_pairs', 'clustered_pairs_odd', 'lognormal', 'dirichlet']
T0 = time.time()
for ps in ['0.1', '0.3', '0.5', '0.65', '1', '2', '6']:
    p = float(ps); pm = mp.mpf(ps); etam = mp.altzeta(pm)
    worst_rel = 0; worst_ratio = 0; arg = None; min_rel_slack_float_screened = np.inf
    for c in range(NC):
        N = 2 * int(rng.integers(1, 11))
        mode = EXTREME[c % len(EXTREME)]
        g, _ = random_gaps(rng, N, mode)
        ell = 10 ** rng.uniform(-1, 1)
        gaps = g * ell
        EF = riesz_energy_np(gaps, p)
        gm = [mp.mpf(z) for z in gaps]
        Em = riesz_energy_mp(gm, pm)
        BR = 2 * etam * mp.fsum(z ** (-pm) for z in gm) / N
        EU = 2 * etam * (mp.fsum(gm) / N) ** (-pm)
        err = abs(mp.mpf(EF) - Em)
        rel = float(err / Em)
        ratio = float(err / min(Em - BR, BR - EU))
        if rel > worst_rel:
            worst_rel = rel
        if ratio > worst_ratio:
            worst_ratio = ratio; arg = (N, mode, float(ell), float((Em - BR) / BR), float((BR - EU) / EU), rel)
    print(f"p={ps:5s}: {NC} extreme cells; max rel float error {worst_rel:.2e}; max |float err|/min(slack1,slack2) = {worst_ratio:.2e} "
          f"at (N,mode,ell,rel slack1,rel slack2,rel err)={arg}   ({time.time()-T0:.0f}s)")
    sys.stdout.flush()

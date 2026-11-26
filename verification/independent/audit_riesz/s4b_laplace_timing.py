#!/usr/bin/env python3
"""timing/accuracy probe of the log-variable Laplace evaluation on one cell (p=0.1 and p=0.65)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mpmath as mp
from chainlib import random_gaps, riesz_energy_mp, riesz_energy_laplace_mp
mp.mp.dps = 30
rng = np.random.default_rng(5)
for ps in ['0.1', '0.65', '2']:
    g, mode = random_gaps(rng, 8, 'clustered_pairs_odd')
    gaps = [mp.mpf(z) for z in g]
    t = time.time(); EH = riesz_energy_mp(gaps, mp.mpf(ps)); t1 = time.time() - t
    t = time.time(); EL = riesz_energy_laplace_mp(gaps, mp.mpf(ps)); t2 = time.time() - t
    print(ps, mode, mp.nstr(EH, 20), mp.nstr(EL, 20), 'rel', mp.nstr(abs(EL-EH)/EH, 3), f'tH={t1:.2f}s tL={t2:.2f}s')

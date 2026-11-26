"""Context checks: (i) exact b-range of the P2 statement (Y_s beats U for every 0<s<1, N=4),
(ii) the 6-site table of notes/chain-stability.md, (iii) T1 numbers, (iv) N=4 global min at b=1/4."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
from chain import Chain

# (i) P2 range
def worst(b, ns=4000):
    ch = Chain(4, b)
    EU = ch.uniform_energy()
    s = np.linspace(1e-4, 1 - 1e-6, ns)
    vals = np.array([ch.energy(np.array([1 + x, 1 - x, 1 - x, 1 + x])) - EU for x in s])
    i = vals.argmax()
    return vals[i], s[i]

print('P2 sufficient bound pi^2/(16 ln 4) =', math.pi ** 2 / (16 * math.log(4)))
for b in [0.3, 0.445, 0.5, 0.7, 0.8, 0.9, 0.9065, 0.9067, 1.0]:
    w, sw = worst(b)
    print(f'  b={b}: max_s [E(Y_s)-E(U)] = {w:+.3e} at s={sw:.4f}')
bP2 = brentq(lambda b: worst(b)[0], 0.5, 0.95, xtol=1e-10)
print('exact sup of b with E(Y_s)<E(U) for all s in (0,1) ~', bP2)

# (ii) 6-site table, a = 3/2, h = 1
ch = Chain(6, 1.5)
print('6-site U :', repr(ch.energy_x(np.array([0, 1, 2, 3, 4, 5.]))), ' note: 0.441305557786')
print('6-site X :', repr(ch.energy_x(np.array([0, 0.74, 0.76, 1.5, 3, 4.5]))), ' note: 0.391612365072')
print('6-site coincident version (0,0.75,0.75,1.5,3,4.5):', repr(ch.energy_x(np.array([0, 0.75, 0.75, 1.5, 3, 4.5]))))

# (iii)/(iv) T1 and N=4 closure minimum at b = 1/4
ch = Chain(4, 0.25)
print('T1 E(U)', repr(ch.uniform_energy()), ' E(X)', repr(ch.energy_x(np.array([0, 1.5, 2, 2.5]))))
print('N=4,b=1/4 coincident-insertion (0,0,1,3)->', repr(ch.energy_x(np.array([0, 0, 1, 3.]))))

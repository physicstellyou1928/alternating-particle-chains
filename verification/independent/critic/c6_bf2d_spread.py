"""Critic check 6 (float): robustness of the c4/c5 2D competitor when the 3-point clusters are spread out
(no near-coincidences): clusters = equilateral triangles of side delta around 0 and the deep hole w."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, importlib.util, sys
spec = importlib.util.spec_from_file_location("c4", os.path.join(os.path.dirname(os.path.abspath(__file__)), "c4_bf2d.py"))
src = open(spec.origin).read().split("# cross-check Fourier vs real-space kernel")[0]
ns = {}; exec(src, ns)
Epm, subl, Ac = ns["Epm"], ns["subl"], ns["Ac"]
w = (Ac[0]+Ac[1])/3
tri = np.array([[np.cos(t), np.sin(t)] for t in (np.pi/2, np.pi/2+2*np.pi/3, np.pi/2+4*np.pi/3)])/np.sqrt(3)
for alpha in (0.3, 0.5, 0.6):
    a2 = max(Epm(T, A, alpha)[0] for _, A, T in subl)
    row = []
    for delta in (0.1, 0.3, 0.5, 0.7, 0.9):
        T = np.vstack([delta*tri, w + delta*tri])
        row.append(f"delta={delta}: {Epm(T, Ac, alpha)[0]-a2:+.3e}")
    print(f"alpha={alpha}: E+-[A2]={a2:.6f}; competitor - A2: " + "  ".join(row))

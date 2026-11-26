import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from stress_min import obj
rng=np.random.default_rng(1)
for N in (4,6,10):
    L=N*2.0
    z=rng.normal(0,1,N)
    H,g=obj(z,L)
    eps=1e-6
    gfd=np.array([(obj(z+eps*np.eye(N)[k],L)[0]-obj(z-eps*np.eye(N)[k],L)[0])/(2*eps) for k in range(N)])
    print(N, np.abs(g-gfd).max(), np.abs(g).max())

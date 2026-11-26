import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from my_chain import hessian_half, f2
D=np.sqrt(np.log(3.0))
rng=np.random.default_rng(7)
def lam(d):
    Hh=hessian_half(d); w=1/np.sqrt(f2(np.asarray(d))); A=Hh*w[:,None]*w[None,:]
    return np.linalg.eigvalsh(A), A
for st in range(6):
    w0=rng.normal(0,0.5,4)
    res=minimize(lambda w: lam(D+w*w)[0][0], w0, method='Nelder-Mead', options=dict(maxiter=3000,xatol=1e-8,fatol=1e-12))
    d=D+res.x**2
    ev,A=lam(d)
    print(st, res.fun, d, ev)
    if res.fun<0.03:
        print(A); print(f2(d))

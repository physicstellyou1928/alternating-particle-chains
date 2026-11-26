"""Critic check 4 (floating point, numpy): does the same high-density mechanism refute the d=2 case of
Betermin-Faulhuber (J. Anal. Math. 2023, arXiv:2007.15977) Conjecture 1.3, which BF say is 'the same
conjecture' as BKN's in 1D?

BF Conj 1.3: f CM on (0,inf), C in A^1_N (unit density, N points per period lattice Lam),
  E_f[C,phi] = (1/N) sum_{i=1}^N sum_{q in C, q != t_i} phi(t_i) phi(q) f(|t_i-q|^2),
  E^pm_f[C] = min over neutral Lam-periodic phi in {+-1},
  claim: A2 is the UNIQUE MAXIMIZER of E^pm_f on A^1_N for all N in 2N  (d=2).
Test with f(s)=exp(-alpha s) (CM), N=6:
  A2 value = max over all 12 index-6 sublattices Lam of A2 of min over 20 neutral phi  (generous to A2)
  competitor C' = two clusters of 3 points (spacing delta) at 0 and w, period lattice of covolume 6.
K(v) = sum_{lam in Lam} exp(-alpha|v+lam|^2) = (pi/alpha)/covol * sum_{k in Lam*} exp(-|k|^2/(4 alpha)) cos(k.v)
E_f[C,phi] = ( sum_{i,j} phi_i phi_j K(t_i-t_j) - N ) / N    (only q=t_i itself removed).
"""
import os, itertools
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

c = np.sqrt(2/np.sqrt(3))
e1 = c*np.array([1.0, 0.0]); e2 = c*np.array([0.5, np.sqrt(3)/2])   # A2, covolume 1

def K_fourier(V, A, alpha, M=None):
    """V: (n,2) displacement vectors; A: 2x2 matrix with rows = basis of Lam."""
    cov = abs(np.linalg.det(A))
    B = 2*np.pi*np.linalg.inv(A).T          # rows = dual basis (A @ B.T = 2 pi I)
    if M is None:
        M = 40
    m = np.arange(-M, M+1)
    mm, nn = np.meshgrid(m, m, indexing="ij")
    k = mm.reshape(-1, 1)*B[0] + nn.reshape(-1, 1)*B[1]
    w = np.exp(-np.sum(k*k, axis=1)/(4*alpha))
    keep = w > 1e-300
    k, w = k[keep], w[keep]
    return (np.pi/alpha)/cov*(np.cos(V @ k.T) @ w)

def K_real(V, A, alpha, M=60):
    m = np.arange(-M, M+1)
    mm, nn = np.meshgrid(m, m, indexing="ij")
    lam = mm.reshape(-1, 1)*A[0] + nn.reshape(-1, 1)*A[1]
    out = []
    for v in V:
        d = v + lam
        out.append(np.sum(np.exp(-alpha*np.sum(d*d, axis=1))))
    return np.array(out)

def Epm(T, A, alpha, Kfun=K_fourier):
    N = len(T)
    D = (T[:, None, :]-T[None, :, :]).reshape(-1, 2)
    G = Kfun(D, A, alpha).reshape(N, N)
    best = np.inf; arg = None
    for plus in itertools.combinations(range(N), N//2):
        phi = -np.ones(N); phi[list(plus)] = 1
        E = (phi @ G @ phi - N)/N
        if E < best:
            best, arg = E, phi
    return best, arg

# all 12 index-6 sublattices of A2 (Hermite normal form) with coset representatives
subl = []
for a in (1, 2, 3, 6):
    d = 6//a
    for b in range(a):
        A = np.array([a*e1, b*e1 + d*e2])
        T = np.array([i*e1 + j*e2 for i in range(a) for j in range(d)])
        subl.append(((a, b, d), A, T))

# competitor: hexagonal period lattice of covolume 6, clusters at 0 and w
Ac = np.sqrt(6)*np.array([e1, e2])
delta = 1e-3
cands_w = {"half-period e1'/2": Ac[0]/2, "deep hole (e1'+e2')/3": (Ac[0]+Ac[1])/3,
           "half (e1'+e2')/2": (Ac[0]+Ac[1])/2}
u = np.array([1.0, 0.0])

# cross-check Fourier vs real-space kernel
for alpha in (0.3, 2.0):
    V = np.array([[0.0, 0.0], [0.3, 0.7], Ac[0]/2])
    print(f"kernel check alpha={alpha}: max|fourier-real| =",
          np.max(np.abs(K_fourier(V, Ac, alpha) - K_real(V, Ac, alpha))))

print(f"\n{'alpha':>6} {'alpha*c^2':>9} {'E+-[A2] (best Lam)':>20} {'E+-[competitor] (best w)':>26} {'comp - A2':>12}")
for alpha in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
    a2 = max((Epm(T, A, alpha)[0], key) for key, A, T in subl)
    comp = []
    for name, w in cands_w.items():
        T = np.array([0*u, delta*u, 2*delta*u, w, w+delta*u, w+2*delta*u])
        comp.append((Epm(T, Ac, alpha)[0], name))
    cb = max(comp)
    print(f"{alpha:6.2f} {alpha*c*c:9.4f} {a2[0]:20.12e} {cb[0]:26.12e} {cb[0]-a2[0]:+12.4e}  (A2 Lam HNF {a2[1]}; comp w: {cb[1]})")

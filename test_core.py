import numpy as np, itertools
from core import *

rng = np.random.default_rng(2026)
def rand_rho(k):
    A = rng.normal(size=(2**k,2**k)) + 1j*rng.normal(size=(2**k,2**k))
    r = A@A.conj().T; return r/np.trace(r)

# 1. QPD reproduces the ideal gate, and coefficients sum (abs) to 1+2|sin2θ|
for th in [0.0, 0.1, np.pi/12, np.pi/8, np.pi/4, 1.1, -0.7]:
    terms = qpd_terms_rzz(th)
    r = rand_rho(2); U = rzz(th)
    target = U@r@U.conj().T
    recon = sum(c*f(r) for c,f in terms)
    assert np.allclose(recon, target, atol=1e-12), (th, np.abs(recon-target).max())
    g = sum(abs(c) for c,_ in terms)
    assert np.isclose(g, cut_gamma_rzz(th)), (th, g, cut_gamma_rzz(th))
print("QPD decomposition verified; gamma_cut(pi/4) =", cut_gamma_rzz(np.pi/4))

# 2. Ideal telegate == RZZ exactly
for th in [0.2, np.pi/4, 1.3]:
    ch = telegate_rzz_channel(th, 1.0, 0.0, 0.0)
    r = rand_rho(2); U = rzz(th)
    assert np.allclose(ch(r), U@r@U.conj().T, atol=1e-12)
print("Noiseless telegate reproduces RZZ exactly")

# 3. PEC gamma for 2q depolarizing matches closed form (15+14p)/(15-16p)
for p in [0.001, 0.01, 0.05, 0.2]:
    R = ptm(lambda r: depolarize(r, p, [0,1], 2), 2)
    g = pec_gamma_pauli(np.diag(R))
    assert np.isclose(g, (15+14*p)/(15-16*p)), (p, g)
print("PEC overhead for depolarizing matches closed form")

# 4. structure of telegate error channel for non-Clifford theta
for th in [np.pi/4, np.pi/12]:
    E = telegate_error_ptm(th, 0.9, 0.0, 0.0)
    off = E - np.diag(np.diag(E))
    print(f"theta={th:.3f}: max off-diagonal of error PTM = {np.abs(off).max():.4f}")

"""Regression tests for the achievable-protocol results (seconds)."""
import numpy as np, re
from protocol_lp import telegate_channel
from noisy_cut import bell_diagonal, BELL
from reduced_lp import gamma_reduced, werner_w, SEP_VERTICES
from protocol_noisy import solve
from core import rzz, Z, embed, ptm, unitary_ptm, PAULI_2Q

rng = np.random.default_rng(3)
Za = embed(Z, [0], 2)
# 1. structure lemma: T_phi = sum_w Za^s U_{±phi}
mapping = {"phi+": (0, 1), "phi-": (1, 1), "psi+": (0, -1), "psi-": (1, -1)}
dev = 0
for _ in range(10):
    W = dict(zip(mapping, rng.dirichlet(np.ones(4)))); phi = rng.uniform(-np.pi, np.pi)
    A = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4)); r = A@A.conj().T; r /= np.trace(r)
    pred = sum(W[k]*((Za if s else np.eye(4))@rzz(g*phi))@r@((Za if s else np.eye(4))@rzz(g*phi)).conj().T for k, (s, g) in mapping.items())
    dev = max(dev, np.abs(telegate_channel(phi, bell_diagonal(W))(r) - pred).max())
assert dev < 1e-12, dev
print(f"structure lemma OK ({dev:.1e})")
# 2. closed form == numeric minimum of single-telegate family inside validity region
def closed(th, F):
    a0, a1, lam = (2*F+1)/3, 2*(1-F)/3, (4*F-1)/3
    return np.cos(2*th) + np.sin(2*th)*2*np.sqrt(6*(1-F))/(4*F-1)
def g1_num(th, F):
    a0, a1, lam = (2*F+1)/3, 2*(1-F)/3, (4*F-1)/3
    ph = np.linspace(1e-5, np.pi/2-1e-5, 200001); x = np.sin(2*th)/(lam*np.sin(2*ph))
    return (x*(1+a1)+np.abs(np.cos(th)**2-x*a0*np.cos(ph)**2)+np.abs(np.sin(th)**2-x*a0*np.sin(ph)**2)).min()
for th, F in [(np.pi/32, 0.8), (np.pi/16, 0.7), (np.pi/64, 0.9)]:
    assert abs(closed(th, F) - g1_num(th, F)) < 1e-8
print("closed form OK")
# 3. reduced-LP protocol reproduces RZZ exactly as real channels
ZZ = PAULI_2Q["ZZ"]
G = {"": np.eye(16), "Za": unitary_ptm(Za), "P": unitary_ptm(ZZ), "ZaP": unitary_ptm(Za@ZZ)}
RK = ptm(lambda r: 1j*(r@ZZ - ZZ@r), 2)
th, F = np.pi/16, 0.7; w = werner_w(F)
g, used = gamma_reduced(th, w, list(np.linspace(-np.pi/2, np.pi/2, 361)))
R = np.zeros((16, 16))
for tag, x in used.items():
    if tag in ("id", "P", "Za", "ZaP"): R += x*G["" if tag == "id" else tag]
    elif tag == "cutK": R += x*RK
    elif tag == "cutZK": R += x*G["Za"]@RK
    else:
        m = re.match(r"(\w*)T\[(\w+),(.+)\]", tag); st = w if m.group(2) == "rho" else SEP_VERTICES[int(m.group(2)[3:])]
        R += x*G[m.group(1)]@ptm(telegate_channel(float(m.group(3)), bell_diagonal(dict(zip(mapping, st)))), 2)
assert np.abs(R - unitary_ptm(rzz(th))).max() < 1e-12
print(f"reduced-LP protocol reconstructs RZZ exactly (γ={g:.4f})")
# 4. noisy solver: noiseless limit agrees with reduced LP; gates under noise
g0 = solve(th, w, 0.0, 0.0, "proposed", np.linspace(-np.pi/2, np.pi/2, 49))
assert abs(g0 - gamma_reduced(th, w, list(np.linspace(-np.pi/2, np.pi/2, 49)) + [th])[0]) < 5e-3, g0
gn = solve(th, w, 0.003, 0.015, "proposed", np.linspace(-np.pi/2, np.pi/2, 49))
assert gn <= min(solve(th, w, 0.003, 0.015, "cut"), solve(th, w, 0.003, 0.015, "purify")) + 1e-7
print(f"noisy solver OK (ideal {g0:.4f}, ibm_like {gn:.4f})")

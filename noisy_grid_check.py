"""Angle-grid convergence of the noisy optimum (Sec. 7, Appendix A) and the joint cut with readout errors.
Usage: python noisy_grid_check.py OUT.csv      (about two minutes)"""
import sys
import numpy as np, pandas as pd
from scipy.optimize import linprog
import protocol_noisy as pn
from core import ptm, rzz, unitary_ptm

werner = lambda F: (F,) + ((1 - F) / 3,) * 3

def components(state, p2, pm):
    """The noisy teleportation channel is exactly A + B cos(2 phi) + C sin(2 phi)."""
    pair = pn.bell_diagonal(dict(zip(pn.BELL_KEYS, state)))
    f = lambda p: ptm(pn.telegate_noisy(p, pair, p2, pm), 2)
    a, b, d = f(0.0), f(np.pi / 2), f(np.pi / 4)
    A, B, C = (a + b) / 2, (a - b) / 2, d - (a + b) / 2
    assert np.abs(f(0.37) - (A + B * np.cos(0.74) + C * np.sin(0.74))).max() < 1e-12
    return A, B, C

def gamma(theta, F, p2, pm, m):
    """Family optimum with m teleported angles (plus theta); m = 1 gives the mixture at the target angle."""
    phi = np.array([theta]) if m == 1 else np.r_[np.linspace(-np.pi / 2, np.pi / 2, m), theta]
    fixed = list(pn.PAULI_PTMS) + [ptm(f, 2) for _, f in pn.cut_terms_noisy(theta, pm)]
    blocks = [np.array(fixed).reshape(len(fixed), -1).T]
    basis = np.stack([np.ones(len(phi)), np.cos(2 * phi), np.sin(2 * phi)])
    for st in [werner(F)] + [tuple(v) for v in pn.SEP_VERTICES]:
        abc = components(st, p2, pm)
        for P in pn.PAULI_PTMS:
            blocks.append(np.stack([(P @ X).ravel() for X in abc], 1) @ basis)
    A = np.hstack(blocks); b = unitary_ptm(rzz(theta)).ravel()
    U, sv, _ = np.linalg.svd(A @ A.T); Q = U[:, : int((sv > 1e-12 * sv[0]).sum())]
    assert np.linalg.norm(b - Q @ (Q.T @ b)) < 1e-9
    Ar, ix = np.unique(np.round(Q.T @ A, 15), axis=1, return_index=True); n = Ar.shape[1]
    r = linprog(np.ones(2 * n), A_eq=np.hstack([Ar, -Ar]), b_eq=Q.T @ b, method="highs")
    if r.status != 0: raise RuntimeError(r.message)
    assert np.abs(A[:, ix] @ (r.x[:n] - r.x[n:]) - b).max() < 1e-6
    return r.fun

def joint_shots(n, total, pm):
    """Shot overhead of the joint cut with readout errors: (simultaneous rotations, rotations at different times)."""
    s = np.sin(2 * total / n); eta = 1 - 2 * pm
    odd = ((1 + s) ** n - (1 - s) ** n) / 2; even = ((1 + s) ** n + (1 - s) ** n) / 2 - 1
    return (1 + 2 * (odd / eta + even * (1 + eta ** -2) / 2)) ** 2, (1 + 2 * (odd + even) / eta ** 2) ** 2

if __name__ == "__main__":
    cases = [("n50 none", .02, .9, 0, 0), ("n50 noise", .02, .9, .003, .015), ("n50 2x noise", .02, .9, .006, .03), ("pi/16 none", np.pi / 16, .8, 0, 0),
             ("pi/16 gates", np.pi / 16, .8, .003, 0), ("pi/16 readout", np.pi / 16, .8, 0, .015), ("pi/16 both", np.pi / 16, .8, .003, .015)]
    rows = [(l, F, p2, pm, *[gamma(t, F, p2, pm, m) for m in (1, 361, 1441, 5761)]) for l, t, F, p2, pm in cases]
    d = pd.DataFrame(rows, columns=["case", "F", "p2", "pm", "mixture", "n361", "n1441", "n5761"]); d.to_csv(sys.argv[1], index=False); print(d.round(6).to_string())
    print("shot overhead, n = 50:", (d.n1441[:3] ** 100).round(2).tolist())
    for pm in (0, .015, .03): print("joint cut, n = 50, pm =", pm, [round(float(v), 1) for v in joint_shots(50, 1, pm)])

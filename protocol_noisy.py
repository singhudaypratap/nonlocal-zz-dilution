"""
Achievable QPD overhead of RZZ(theta) with ONE noisy shared pair AND noisy local hardware.

Noise model (explicit parameters, no defaults):
  p2 : two-qubit depolarizing after each local 2q gate of the telegate (CNOT(a,e1), RZZ(e2,b))
  pm : classical readout flip on every mid-circuit measurement (both telegate measurements and the
       sign measurements inside the resource-free cut terms)
Pauli corrections are applied in software (Pauli-frame tracking) and are therefore noiseless.
Single-qubit gates (S, H) are taken as ideal; their error is ~10x below 2q error on current hardware.

Dictionaries (each element is LOCC, uses the pair at most once, cost 1 per unit coefficient):
  'cut'      : 16 Pauli channels + the 6 terms of the optimal RZZ(theta) cut with noisy readout
  'purify'   : 'cut' + noisy telegate of RZZ(theta) through rho and through 6 separable Bell-diag states,
               each dressed by 16 Paulis after
  'proposed' : 'cut' + the same, at a grid of telegate angles phi (the angle-dilution family)
"""
from __future__ import annotations

import numpy as np
from functools import lru_cache
from scipy.optimize import linprog

from core import (embed, apply_unitary, depolarize, partial_trace_keep, rzz, X, Z, H, PAULI_1Q,
                  PAULI_LABELS_2Q, PAULI_2Q, ptm, unitary_ptm)
from noisy_cut import bell_diagonal
from reduced_lp import SEP_VERTICES

BELL_KEYS = ["phi+", "phi-", "psi+", "psi-"]


def telegate_noisy(theta: float, pair: np.ndarray, p2: float, pm: float):
    n = 4
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    P = [np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)]

    def measure_correct(rho, q_meas, corr_op, corr_q):
        out = np.zeros_like(rho)
        for m in (0, 1):
            Pm = embed(P[m], [q_meas], n)
            br = Pm @ rho @ Pm
            for rec in (0, 1):
                pr = (1 - pm) if rec == m else pm
                b2 = apply_unitary(br, corr_op, [corr_q], n) if rec == 1 else br
                out += pr * b2
        return out

    def ch(rho_ab):
        rho = np.kron(rho_ab, pair)
        perm = [0, 2, 3, 1]
        rho = rho.reshape([2] * 8).transpose(perm + [4 + p for p in perm]).reshape(16, 16)
        rho = apply_unitary(rho, CNOT, [0, 1], n)
        rho = depolarize(rho, p2, [0, 1], n)
        rho = measure_correct(rho, 1, X, 2)
        rho = apply_unitary(rho, rzz(theta), [2, 3], n)
        rho = depolarize(rho, p2, [2, 3], n)
        rho = apply_unitary(rho, H, [2], n)
        rho = measure_correct(rho, 2, Z, 0)
        return partial_trace_keep(rho, [0, 3], n)

    return ch


def cut_terms_noisy(theta: float, pm: float):
    """Optimal QPD terms of RZZ(theta); sign-weighted Z measurements suffer readout flips:
    the signed map becomes (1-2pm)(Π0 ρ Π0 − Π1 ρ Π1)."""
    c, s = np.cos(theta), np.sin(theta)
    P0 = np.diag([1, 0]).astype(complex); P1 = np.diag([0, 1]).astype(complex)
    Sg = np.diag([1, 1j]); Sd = Sg.conj().T

    def meas_sign(r, q):
        A0, A1 = embed(P0, [q], 2), embed(P1, [q], 2)
        return (1 - 2 * pm) * (A0 @ r @ A0 - A1 @ r @ A1)

    def u(r, U, q):
        Uf = embed(U, [q], 2); return Uf @ r @ Uf.conj().T

    ZZ = PAULI_2Q["ZZ"]; w = s * c
    return [(c * c, lambda r: r), (s * s, lambda r: ZZ @ r @ ZZ),
            (w, lambda r: u(meas_sign(r, 0), Sg, 1)), (-w, lambda r: u(meas_sign(r, 0), Sd, 1)),
            (w, lambda r: u(meas_sign(r, 1), Sg, 0)), (-w, lambda r: u(meas_sign(r, 1), Sd, 0))]


PAULI_PTMS = [unitary_ptm(PAULI_2Q[l]) for l in PAULI_LABELS_2Q]


@lru_cache(maxsize=None)
def _tele_ptm(phi: float, w: tuple, p2: float, pm: float) -> np.ndarray:
    return ptm(telegate_noisy(phi, bell_diagonal(dict(zip(BELL_KEYS, w))), p2, pm), 2)


def solve(theta: float, w: tuple, p2: float, pm: float, mode: str, phis=None) -> float:
    cols = list(PAULI_PTMS)
    cols += [ptm(f, 2) for _, f in cut_terms_noisy(theta, pm)]
    if mode in ("purify", "proposed"):
        angles = [theta] if mode == "purify" else sorted(set(float(p) for p in phis) | {float(theta)})  # proposed ⊇ purify
        states = [tuple(w)] + [tuple(v) for v in SEP_VERTICES]
        for phi in angles:
            for st in states:
                R = _tele_ptm(float(phi), st, p2, pm)
                cols += [Pp @ R for Pp in PAULI_PTMS]
    elif mode != "cut":
        raise ValueError(mode)
    A = np.array([c.ravel() for c in cols]).T
    b = unitary_ptm(rzz(theta)).ravel()
    n = A.shape[1]
    res = linprog(np.ones(2 * n), A_eq=np.hstack([A, -A]), b_eq=b, bounds=[(0, None)] * (2 * n), method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        raise RuntimeError(f"{mode}: {res.message}")
    x = res.x[:n] - res.x[n:]
    resid = np.abs(A @ x - b).max()
    # PTM reconstruction must be exact to LP precision; 1e-7 on PTM entries changes gamma by < 1e-6
    if resid > 1e-7:
        raise AssertionError(f"{mode}: PTM residual {resid:.2e} at theta={theta!r}, w={w}, p2={p2}, pm={pm}")
    return float(np.abs(x).sum())

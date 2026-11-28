"""
Achievable (LOCC, one noisy shared pair) upper bound on the QPD overhead of RZZ(θ) = exp(-iθ ZZ).

Every dictionary element is a CPTP map that Alice (qubit a) and Bob (qubit b) can implement with
local operations, classical communication and AT MOST ONE use of the shared two-qubit state ρ:
  (C)  cut terms: the 6 local channels of the optimal QPD of RZZ(ψ) (no pair used);
  (T)  telegated RZZ(φ) through ρ (Eisert cat-entangler protocol, exact simulation), optionally followed
       by the local terms of the QPD of RZZ(θ-φ), and wrapped in local Pauli frames P_out ∘ · ∘ P_in;
  (S)  the same telegate protocol with a separable state σ in place of ρ (LOCC with shared randomness).
The LP  min Σ|c_i|  s.t.  Σ c_i R_i = R_U  (PTMs) gives an achievable γ_LOCC(θ, ρ) ≥ γ_PPT(θ, ρ).
"""
from __future__ import annotations

import itertools
import numpy as np
from scipy.optimize import linprog

from core import (embed, apply_unitary, partial_trace_keep, rzz, X, Z, H, PAULI_1Q,
                  ptm, unitary_ptm, qpd_terms_rzz, cut_gamma_rzz)
from noisy_cut import bell_diagonal, werner, BELL


def telegate_channel(theta: float, pair: np.ndarray):
    """Exact channel on (a,b) of the Eisert telegate of RZZ(θ) using shared 2-qubit state `pair`
    on (e1 at Alice, e2 at Bob). Ideal local gates and measurements."""
    n = 4
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    P = [np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)]

    def ch(rho_ab):
        rho = np.kron(rho_ab, pair)  # (a, b, e1, e2)
        perm = [0, 2, 3, 1]          # -> (a, e1, e2, b)
        rho = rho.reshape([2] * 8).transpose(perm + [4 + p for p in perm]).reshape(16, 16)
        rho = apply_unitary(rho, CNOT, [0, 1], n)
        out = np.zeros_like(rho)
        for m in (0, 1):
            Pm = embed(P[m], [1], n)
            br = Pm @ rho @ Pm
            if m == 1:
                br = apply_unitary(br, X, [2], n)
            out += br
        rho = apply_unitary(out, rzz(theta), [2, 3], n)
        rho = apply_unitary(rho, H, [2], n)
        out = np.zeros_like(rho)
        for m in (0, 1):
            Pm = embed(P[m], [2], n)
            br = Pm @ rho @ Pm
            if m == 1:
                br = apply_unitary(br, Z, [0], n)
            out += br
        return partial_trace_keep(out, [0, 3], n)

    return ch


def pauli_frame_ptm(la: str, lb: str) -> np.ndarray:
    U = np.kron(PAULI_1Q[la], PAULI_1Q[lb])
    return unitary_ptm(U)


SEPARABLE_PAIRS = {
    "classZ": 0.5 * (np.outer(BELL["phi+"], BELL["phi+"]) + np.outer(BELL["phi-"], BELL["phi-"])),
    "classX": 0.5 * (np.outer(BELL["phi+"], BELL["phi+"]) + np.outer(BELL["psi+"], BELL["psi+"])),
    "werner0": werner(0.0 + 1e-12) if False else bell_diagonal({"phi+": 0.0, "phi-": 1/3, "psi+": 1/3, "psi-": 1/3}),
    "maxmixed": np.eye(4, dtype=complex) / 4,
}


def build_dictionary(theta: float, pair: np.ndarray, phis: list[float]):
    cols, tags = [], []
    paulis = "IXYZ"
    frames = {(a, b): pauli_frame_ptm(a, b) for a in paulis for b in paulis}
    # (C) cut terms for RZZ(theta)
    for k, (c, f) in enumerate(qpd_terms_rzz(theta)):
        cols.append(ptm(f, 2)); tags.append(f"cut{k}")
    states = {"rho": pair, **SEPARABLE_PAIRS}
    for phi in phis:
        rest_terms = qpd_terms_rzz(theta - phi)
        rest_ptms = [ptm(f, 2) for _, f in rest_terms]
        for sname, s in states.items():
            Rt = ptm(telegate_channel(phi, s), 2)
            for (pa, pb), Fin in frames.items():
                base = Rt @ Fin
                for (qa, qb), Fout in [((pa, pb), frames[(pa, pb)]), (("I", "I"), frames[("I", "I")])]:
                    for k, Rr in enumerate(rest_ptms):
                        cols.append(Rr @ Fout @ base)
                        tags.append(f"T[{sname},phi={phi:.4f},in={pa}{pb},out={qa}{qb},rest{k}]")
    return np.array(cols), tags


def gamma_locc(theta: float, pair: np.ndarray, phis: list[float]):
    cols, tags = build_dictionary(theta, pair, phis)
    target = unitary_ptm(rzz(theta)).ravel()
    A = np.array([c.ravel() for c in cols]).T  # 256 x N
    N = A.shape[1]
    res = linprog(np.ones(2 * N), A_eq=np.hstack([A, -A]), b_eq=target,
                  bounds=[(0, None)] * (2 * N), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    c = res.x[:N] - res.x[N:]
    recon = A @ c
    assert np.abs(recon - target).max() < 1e-8, np.abs(recon - target).max()
    used = sorted([(abs(c[i]), c[i], tags[i]) for i in range(N) if abs(c[i]) > 1e-9], reverse=True)
    return float(np.abs(c).sum()), used

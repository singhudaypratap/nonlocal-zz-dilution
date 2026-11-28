"""
Optimal sampling overhead of a nonlocal RZZ(θ) = exp(-iθ Z⊗Z) assisted by ONE
noisy shared two-qubit resource ρ (Bell-diagonal), via quasiprobability
decomposition (QPD).

Lower bound: optimise over PPT-preserving maps Λ: (A A' | B B') -> (A | B)
(PPT ⊇ LOCC, so this lower-bounds the LOCC-QPD overhead).
    γ_PPT(ρ → U) = min p1 + p2
    s.t.  J_U = link(J_1, ρ) − link(J_2, ρ),
          Tr_out J_i = p_i · I,  J_i ⪰ 0,  J_i^{T_Bob} ⪰ 0.

Subsystem order of the map Choi matrix J (input first, then output):
    [A, B, A', B', Ao, Bo]  each a qubit, Alice = {A, A', Ao}, Bob = {B, B', Bo}.
"""
from __future__ import annotations

import itertools
import numpy as np
import cvxpy as cp

from core import rzz

BELL = {
    "phi+": np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2),
    "phi-": np.array([1, 0, 0, -1], dtype=complex) / np.sqrt(2),
    "psi+": np.array([0, 1, 1, 0], dtype=complex) / np.sqrt(2),
    "psi-": np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2),
}


def bell_diagonal(weights: dict[str, float]) -> np.ndarray:
    w = np.array([weights[k] for k in BELL])
    if np.any(w < -1e-12) or abs(w.sum() - 1) > 1e-12:
        raise ValueError(f"invalid Bell-diagonal weights {weights}")
    return sum(weights[k] * np.outer(v, v.conj()) for k, v in BELL.items())


def werner(F: float) -> np.ndarray:
    r = (1 - F) / 3
    return bell_diagonal({"phi+": F, "phi-": r, "psi+": r, "psi-": r})


def unitary_choi(U: np.ndarray) -> np.ndarray:
    """Choi of X -> U X U† on order [inputs, outputs] (unnormalised)."""
    d = U.shape[0]
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1
            J += np.kron(Eij, U @ Eij @ U.conj().T)
    return J


def gamma_ppt(theta: float, rho: np.ndarray, solver: str) -> tuple[float, str]:
    """PPT lower bound on the ρ-assisted QPD overhead of RZZ(θ)."""
    dims = [2] * 6
    JU = unitary_choi(rzz(theta))  # order [A, B, Ao, Bo]
    # link with resource: J_eff = Σ_rs ρ_rs S_r^T J S_s, where S_r embeds
    # (a,b,ao,bo) into the full index with resource index r = (a',b') fixed.
    S = []
    for r in range(4):
        Sr = np.zeros((64, 16))
        for a, b, ao, bo in itertools.product(range(2), repeat=4):
            full = ((((a * 2 + b) * 4 + r) * 2 + ao) * 2 + bo)
            small = ((a * 2 + b) * 2 + ao) * 2 + bo
            Sr[full, small] = 1.0
        S.append(Sr)

    def link(J):
        return sum(rho[r, s] * (S[r].T @ J @ S[s])
                   for r in range(4) for s in range(4) if abs(rho[r, s]) > 0)

    import scipy.sparse as sp
    # Partial transpose on Bob's qubits (axes 1,3,5) as a sparse permutation
    # of vec(J) (column-major, matching cp.vec default order 'F').
    n = 6
    idx = np.arange(64 * 64).reshape(64, 64, order="F")  # idx[row, col] = position in vec
    perm_src = np.empty(64 * 64, dtype=int)
    for row in range(64):
        rb = [(row >> (n - 1 - k)) & 1 for k in range(n)]
        for col in range(64):
            cb = [(col >> (n - 1 - k)) & 1 for k in range(n)]
            r2, c2 = rb[:], cb[:]
            for ax in (1, 3, 5):
                r2[ax], c2[ax] = cb[ax], rb[ax]
            nr = int("".join(map(str, r2)), 2)
            nc = int("".join(map(str, c2)), 2)
            perm_src[idx[nr, nc]] = idx[row, col]  # K[nr,nc] = J[row,col]
    P = sp.csr_matrix((np.ones(4096), (np.arange(4096), perm_src)), shape=(4096, 4096))

    def ppt_bob(J):
        return cp.reshape(P @ cp.vec(J, order="F"), (64, 64), order="F")

    J1 = cp.Variable((64, 64), hermitian=True)
    J2 = cp.Variable((64, 64), hermitian=True)
    p1, p2 = cp.Variable(nonneg=True), cp.Variable(nonneg=True)
    cons = [
        J1 >> 0, J2 >> 0,
        ppt_bob(J1) >> 0, ppt_bob(J2) >> 0,
        cp.partial_trace(J1, [16, 4], axis=1) == p1 * np.eye(16),
        cp.partial_trace(J2, [16, 4], axis=1) == p2 * np.eye(16),
        link(J1) - link(J2) == JU,
    ]
    prob = cp.Problem(cp.Minimize(p1 + p2), cons)
    if solver == "CLARABEL":
        prob.solve(solver="CLARABEL")
    elif solver == "SCS":
        prob.solve(solver="SCS", eps=1e-6, max_iters=100000)
    else:
        raise ValueError(f"unknown solver {solver}")
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"SDP status {prob.status}")
    return float(prob.value), prob.status

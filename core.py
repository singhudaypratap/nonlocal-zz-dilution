"""
Paper 1 core: exact channels for cross-core RZZ execution on modular QPUs.

Conventions
-----------
* Gate of interest: U(theta) = exp(-i * theta * Z_a Z_b).  theta = pi/4 is
  CNOT/CZ-equivalent (maximally entangling, up to local Cliffords).
* Qubit ordering: big-endian, qubit 0 is the most significant bit.
* Density matrices are complex128 numpy arrays of shape (2**n, 2**n).
* Werner Bell pair with fidelity F:
      rho = F |Phi+><Phi+| + (1-F)/3 (|Phi-><Phi-| + |Psi+><Psi+| + |Psi-><Psi-|)

No experimental parameter has a default value (scientific-coding rule 4).
"""
from __future__ import annotations

import itertools
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
PAULI_1Q = {"I": I2, "X": X, "Y": Y, "Z": Z}
PAULI_LABELS_2Q = ["".join(p) for p in itertools.product("IXYZ", repeat=2)]
PAULI_2Q = {lab: np.kron(PAULI_1Q[lab[0]], PAULI_1Q[lab[1]]) for lab in PAULI_LABELS_2Q}


# ---------------------------------------------------------------- utilities
def embed(op: np.ndarray, targets: list[int], n: int) -> np.ndarray:
    """Embed a k-qubit operator acting on `targets` (in given order) into n qubits."""
    k = len(targets)
    assert op.shape == (2**k, 2**k)
    assert len(set(targets)) == k and all(0 <= t < n for t in targets)
    rest = [q for q in range(n) if q not in targets]
    perm = list(targets) + rest
    full = np.kron(op, np.eye(2 ** (n - k), dtype=complex))
    # full acts on ordering `perm`; permute back to 0..n-1
    full = full.reshape([2] * (2 * n))
    inv = np.argsort(perm)
    full = full.transpose(list(inv) + [n + i for i in inv])
    return full.reshape(2**n, 2**n)


def apply_unitary(rho: np.ndarray, U: np.ndarray, targets: list[int], n: int) -> np.ndarray:
    Uf = embed(U, targets, n)
    return Uf @ rho @ Uf.conj().T


def depolarize(rho: np.ndarray, p: float, targets: list[int], n: int) -> np.ndarray:
    """k-qubit depolarizing: (1-p) rho + p/(4^k - 1) sum_{P != I} P rho P."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"depolarizing probability out of range: {p}")
    k = len(targets)
    labels = ["".join(s) for s in itertools.product("IXYZ", repeat=k)][1:]
    out = (1.0 - p) * rho
    for lab in labels:
        P = PAULI_1Q[lab[0]]
        for c in lab[1:]:
            P = np.kron(P, PAULI_1Q[c])
        Pf = embed(P, targets, n)
        out = out + (p / len(labels)) * (Pf @ rho @ Pf.conj().T)
    return out


def partial_trace_keep(rho: np.ndarray, keep: list[int], n: int) -> np.ndarray:
    rho_t = rho.reshape([2] * (2 * n))
    trace_out = [q for q in range(n) if q not in keep]
    # contract ket/bra indices of traced qubits
    letters = "abcdefghijklmnopqrstuvwxyz"
    ket = list(letters[:n])
    bra = list(letters[n:2 * n])
    for q in trace_out:
        bra[q] = ket[q]
    out_idx = [ket[q] for q in keep] + [bra[q] for q in keep]
    expr = "".join(ket) + "".join(bra) + "->" + "".join(out_idx)
    k = len(keep)
    return np.einsum(expr, rho_t).reshape(2**k, 2**k)


def rzz(theta: float) -> np.ndarray:
    """exp(-i theta Z⊗Z)."""
    return np.diag(np.exp(-1j * theta * np.array([1, -1, -1, 1]))).astype(complex)


def werner_bell(F: float) -> np.ndarray:
    if not 0.25 <= F <= 1.0:
        raise ValueError(f"Werner fidelity must be in [1/4, 1], got {F}")
    s = 1 / np.sqrt(2)
    phi_p = np.array([s, 0, 0, s], dtype=complex)
    phi_m = np.array([s, 0, 0, -s], dtype=complex)
    psi_p = np.array([0, s, s, 0], dtype=complex)
    psi_m = np.array([0, s, -s, 0], dtype=complex)
    proj = lambda v: np.outer(v, v.conj())
    return F * proj(phi_p) + (1 - F) / 3 * (proj(phi_m) + proj(psi_p) + proj(psi_m))


# ------------------------------------------------- channel <-> PTM tools
def ptm(channel, k: int) -> np.ndarray:
    """Pauli transfer matrix R_ij = Tr(P_i Λ(P_j)) / 2^k of a k-qubit channel."""
    labels = ["".join(s) for s in itertools.product("IXYZ", repeat=k)]
    mats = []
    for lab in labels:
        P = PAULI_1Q[lab[0]]
        for c in lab[1:]:
            P = np.kron(P, PAULI_1Q[c])
        mats.append(P)
    R = np.zeros((4**k, 4**k))
    for j, Pj in enumerate(mats):
        out = channel(Pj)
        for i, Pi in enumerate(mats):
            val = np.trace(Pi @ out) / 2**k
            assert abs(val.imag) < 1e-10, val
            R[i, j] = val.real
    return R


def unitary_ptm(U: np.ndarray) -> np.ndarray:
    k = int(np.log2(U.shape[0]))
    return ptm(lambda r: U @ r @ U.conj().T, k)


def pauli_fidelities_after_twirl(error_ptm: np.ndarray) -> np.ndarray:
    """Pauli twirling keeps only the diagonal of the error PTM (Pauli eigenvalues f_Q)."""
    return np.diag(error_ptm).copy()


def pec_gamma_pauli(f: np.ndarray) -> float:
    """
    Sampling overhead of exactly inverting a Pauli channel with Pauli
    eigenvalues f (length 4^k, f[0] = 1).  Inverse has eigenvalues 1/f;
    its quasi-probabilities over Pauli conjugations are
        q_P = 4^-k sum_Q (-1)^{<P,Q>} / f_Q ,  gamma = sum_P |q_P|.
    """
    k = int(round(np.log(len(f)) / np.log(4)))
    assert abs(f[0] - 1) < 1e-9, "channel must be trace preserving"
    if np.any(f <= 0):
        raise ValueError("Pauli channel not invertible by PEC (non-positive fidelity)")
    labels = ["".join(s) for s in itertools.product("IXYZ", repeat=k)]

    def commute(a: str, b: str) -> int:
        anti = sum(1 for x, y in zip(a, b) if x != "I" and y != "I" and x != y)
        return 1 if anti % 2 == 0 else -1

    S = np.array([[commute(a, b) for b in labels] for a in labels], dtype=float)
    q = S @ (1.0 / f) / 4**k
    assert abs(q.sum() - 1.0) < 1e-9  # q_I + ... sums to inverse's f_I = 1
    return float(np.abs(q).sum())


# ------------------------------------------------------------- gate cut
def cut_gamma_rzz(theta: float) -> float:
    """Optimal QPD overhead for exp(-i theta ZZ) (Mitarai & Fujii 2021; Piveteau & Sutter 2024)."""
    return 1.0 + 2.0 * abs(np.sin(2.0 * theta))


def qpd_terms_rzz(theta: float):
    """
    Explicit LOCC quasi-probability decomposition of rho -> U rho U^†, U = exp(-i θ ZZ):
      U ρ U† = cos²θ ρ + sin²θ (ZZ)ρ(ZZ) + sinθcosθ · i[ρ, Z⊗Z]
    and  i[ρ, Z⊗Z]  is written with local Z-measurements (sign-weighted) and S/S† gates.
    Returns list of (coefficient, local channel acting on 2-qubit ρ).
    The decomposition is verified numerically in tests, not assumed.
    """
    c, s = np.cos(theta), np.sin(theta)
    P0 = np.diag([1, 0]).astype(complex)
    P1 = np.diag([0, 1]).astype(complex)
    Sg = np.diag([1, 1j])  # S = e^{iπ/4} e^{-iπ/4 Z}
    Sd = Sg.conj().T

    def meas_sign(rho, q):  # ρ -> Π0 ρ Π0 − Π1 ρ Π1 on qubit q (sign-weighted Z measurement)
        A0 = embed(P0, [q], 2)
        A1 = embed(P1, [q], 2)
        return A0 @ rho @ A0 - A1 @ rho @ A1

    def u(rho, U, q):
        Uf = embed(U, [q], 2)
        return Uf @ rho @ Uf.conj().T

    terms = [
        (c * c, lambda r: r),
        (s * s, lambda r: PAULI_2Q["ZZ"] @ r @ PAULI_2Q["ZZ"]),
    ]
    # i[ρ, Z⊗Z] = Σ terms below with coefficient s*c each (signs fixed by test)
    w = s * c
    terms += [
        (+w, lambda r: u(meas_sign(r, 0), Sg, 1)),
        (-w, lambda r: u(meas_sign(r, 0), Sd, 1)),
        (+w, lambda r: u(meas_sign(r, 1), Sg, 0)),
        (-w, lambda r: u(meas_sign(r, 1), Sd, 0)),
    ]
    return terms


# ------------------------------------------------------------- telegate
def telegate_rzz_channel(theta: float, F_epr: float, p2_local: float, p_meas: float):
    """
    Effective 2-qubit channel on (a, b) of the entanglement-assisted remote
    RZZ (Eisert et al. 2000 cat-entangler / disentangler):
      qubits: 0=a (QPU1 data), 1=e1 (QPU1 comm), 2=e2 (QPU2 comm), 3=b (QPU2 data)
      1. CNOT(a->e1)                       [+ local 2q depolarizing p2_local]
      2. measure e1 (Z); if 1: X on e2      [readout flip prob p_meas]
      3. RZZ(theta) on (e2, b)             [+ local 2q depolarizing p2_local]
      4. measure e2 in X basis; if 1: Z on a [readout flip prob p_meas]
    The Bell pair (e1,e2) is a Werner state with fidelity F_epr.
    Returns a function rho_ab -> rho_ab'.
    """
    n = 4
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    P = [np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)]
    bell = werner_bell(F_epr)

    def channel(rho_ab: np.ndarray) -> np.ndarray:
        # build ρ_a ⊗ ρ_e1e2 ⊗ ρ_b with ordering (a, e1, e2, b)
        rho = np.kron(rho_ab, bell)  # order (a, b, e1, e2)
        perm = [0, 2, 3, 1]  # new position i holds old qubit perm[i]
        rt = rho.reshape([2] * 8).transpose(perm + [4 + p for p in perm])
        rho = rt.reshape(16, 16)

        rho = apply_unitary(rho, CNOT, [0, 1], n)
        rho = depolarize(rho, p2_local, [0, 1], n)
        # step 2: measure e1, record (possibly flipped) outcome, correct e2
        out = np.zeros_like(rho)
        for m in (0, 1):
            Pm = embed(P[m], [1], n)
            branch = Pm @ rho @ Pm
            for rec in (0, 1):
                prob_rec = (1 - p_meas) if rec == m else p_meas
                br = branch.copy()
                if rec == 1:
                    br = apply_unitary(br, X, [2], n)
                out += prob_rec * br
        rho = out
        rho = apply_unitary(rho, rzz(theta), [2, 3], n)
        rho = depolarize(rho, p2_local, [2, 3], n)
        # step 4: X-basis measurement of e2 = H then Z measurement
        rho = apply_unitary(rho, H, [2], n)
        out = np.zeros_like(rho)
        for m in (0, 1):
            Pm = embed(P[m], [2], n)
            branch = Pm @ rho @ Pm
            for rec in (0, 1):
                prob_rec = (1 - p_meas) if rec == m else p_meas
                br = branch.copy()
                if rec == 1:
                    br = apply_unitary(br, Z, [0], n)
                out += prob_rec * br
        rho_out = partial_trace_keep(out, [0, 3], n)
        assert abs(np.trace(rho_out) - np.trace(rho_ab)) < 1e-9
        return rho_out

    return channel


def telegate_error_ptm(theta: float, F_epr: float, p2_local: float, p_meas: float) -> np.ndarray:
    """PTM of the error channel E = U(θ)^† ∘ Λ_telegate (so Λ = U ∘ E)."""
    R_lam = ptm(telegate_rzz_channel(theta, F_epr, p2_local, p_meas), 2)
    R_u = unitary_ptm(rzz(theta))
    return R_u.T @ R_lam  # R_u is orthogonal; R_u^{-1} = R_u^T


def telegate_gamma(theta: float, F_epr: float, p2_local: float, p_meas: float) -> tuple[float, float]:
    """(PEC overhead after Pauli twirling, process infidelity) of the telegated RZZ."""
    E = telegate_error_ptm(theta, F_epr, p2_local, p_meas)
    f = pauli_fidelities_after_twirl(E)
    process_fid = f.sum() / 16.0
    return pec_gamma_pauli(f), 1.0 - process_fid


# ------------------------------------------- optimal QPD overhead (diamond norm)
def choi_from_ptm(R: np.ndarray) -> np.ndarray:
    """Choi matrix J = sum_ij |i><j| ⊗ Φ(|i><j|) of the map with PTM R (k qubits)."""
    k = int(round(np.log(R.shape[0]) / np.log(4)))
    d = 2**k
    labels = ["".join(s) for s in itertools.product("IXYZ", repeat=k)]
    mats = []
    for lab in labels:
        P = PAULI_1Q[lab[0]]
        for c in lab[1:]:
            P = np.kron(P, PAULI_1Q[c])
        mats.append(P)

    def phi(A):
        coeffs = np.array([np.trace(P @ A) / d for P in mats])  # A = Σ a_j P_j
        out_c = R @ coeffs
        return sum(c * P for c, P in zip(out_c, mats))

    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1
            J += np.kron(Eij, phi(Eij))
    return J


def diamond_norm(R: np.ndarray) -> float:
    """
    Diamond norm of a Hermiticity-preserving map (given by its PTM), using the
    HP-map SDP:  ||Φ||_⋄ = min ||Tr_out(J+ + J-)||_∞  s.t.  J = J+ − J-,  J± ⪰ 0.
    For an HPTP map this equals the optimal sampling overhead of simulating it
    by a quasi-probability mixture of CPTP maps (Regula, Takagi & Gu,
    Quantum 5, 522 (2021)).
    """
    import cvxpy as cp

    J = choi_from_ptm(R)
    assert np.allclose(J, J.conj().T, atol=1e-12), "map is not Hermiticity preserving"
    J = (J + J.conj().T) / 2
    d = int(round(np.sqrt(J.shape[0])))
    Yp = cp.Variable((d * d, d * d), hermitian=True)
    Ym = cp.Variable((d * d, d * d), hermitian=True)
    t = cp.Variable()
    cons = [Yp >> 0, Ym >> 0, Yp - Ym == J,
            cp.partial_trace(Yp + Ym, [d, d], axis=1) << t * np.eye(d)]
    # Certified bounds: lower = ||J||_1 / d (t >= Tr(Y+ + Y-)/d >= ||J||_1/d);
    # upper = feasible Jordan split Y± = J± -> λmax(Tr_out |J|).
    w, V = np.linalg.eigh(J)
    absJ = (V * np.abs(w)) @ V.conj().T
    lower = np.abs(w).sum() / d
    upper = np.linalg.eigvalsh(absJ.reshape(d, d, d, d).trace(axis1=1, axis2=3)).max()
    if upper - lower < 1e-9:
        return float(upper)
    prob = cp.Problem(cp.Minimize(t), cons)
    prob.solve(solver="CLARABEL")
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"diamond-norm SDP status {prob.status}")
    val = float(prob.value)
    if not (lower - 1e-6 <= val <= upper + 1e-6):
        raise RuntimeError(f"SDP value {val} outside certified bounds [{lower}, {upper}]")
    return val


def telegate_gamma_optimal(theta: float, F_epr: float, p2_local: float, p_meas: float) -> float:
    """Optimal mitigation overhead ||E^{-1}||_⋄ for the exact (coherent+incoherent) telegate error E."""
    E = telegate_error_ptm(theta, F_epr, p2_local, p_meas)
    return diamond_norm(np.linalg.inv(E))

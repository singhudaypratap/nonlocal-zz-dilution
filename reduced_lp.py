"""
Reduced (algebraic) LP for Pauli-dressed telegate protocols with a Bell-diagonal resource.

Structure lemma (verified numerically to 3e-16, see exp4): teleporting U_phi = exp(-i phi ZZ) through a
Bell-diagonal pair with weights w = (w_I, w_Z, w_X, w_Y) for (phi+, phi-, psi+, psi-) gives
    T_phi = w_I U_phi + w_Z Zа∘U_phi + w_X U_-phi + w_Y Za∘U_-phi .
Every map involved lies in the 6-dim span of
    id, P (conj. by ZZ), Za (conj. by Z_a), ZaP (conj. by Z_b), K(rho)=i[rho,ZZ], Za∘K,
with U_phi = cos^2 phi id + sin^2 phi P + sin phi cos phi K.
Implementable unit-cost elements (LOCC, <= 1 use of the pair):
    local Pauli channels id, P, Za, ZaP;  G∘T_phi(rho) and G∘T_phi(sigma) for Pauli dressing G and
    separable Bell-diagonal sigma (6 vertices of the separable octahedron);
    K and Za∘K via the optimal resource-free cut at cost 4 per unit coefficient.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

ID, P, ZA, ZAP, K, ZK = range(6)


def act_Z(v):   # Za ∘ (.)
    return np.array([v[ZA], v[ZAP], v[ID], v[P], v[ZK], v[K]])


def act_P(v):   # P ∘ (.)   (P∘K = -K)
    return np.array([v[P], v[ID], v[ZAP], v[ZA], -v[K], -v[ZK]])


def U_vec(phi):
    c2, s2, sc = np.cos(phi) ** 2, np.sin(phi) ** 2, np.sin(phi) * np.cos(phi)
    v = np.zeros(6); v[ID], v[P], v[K] = c2, s2, sc
    return v


def T_vec(phi, w):
    wI, wZ, wX, wY = w
    u, um = U_vec(phi), U_vec(-phi)
    return wI * u + wZ * act_Z(u) + wX * um + wY * act_Z(um)


SEP_VERTICES = [np.array(v) / 2 for v in
                [(1, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1), (0, 0, 1, 1)]]


def gamma_reduced(theta: float, w, phis) -> tuple[float, dict]:
    cols, cost, tags = [], [], []
    for name, e in [("id", ID), ("P", P), ("Za", ZA), ("ZaP", ZAP)]:
        v = np.zeros(6); v[e] = 1; cols.append(v); cost.append(1.0); tags.append(name)
    for name, e in [("cutK", K), ("cutZK", ZK)]:
        v = np.zeros(6); v[e] = 1; cols.append(v); cost.append(4.0); tags.append(name)
    for phi in phis:
        for sname, s in [("rho", np.asarray(w))] + [(f"sep{i}", sv) for i, sv in enumerate(SEP_VERTICES)]:
            t = T_vec(phi, s)
            for gname, g in [("", t), ("Za", act_Z(t)), ("P", act_P(t)), ("ZaP", act_Z(act_P(t)))]:
                cols.append(g); cost.append(1.0); tags.append(f"{gname}T[{sname},{float(phi)!r}]")
    A = np.array(cols).T
    c = np.array(cost)
    b = U_vec(theta)
    n = A.shape[1]
    res = linprog(np.concatenate([c, c]), A_eq=np.hstack([A, -A]), b_eq=b, bounds=[(0, None)] * (2 * n), method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        raise RuntimeError(res.message)
    x = res.x[:n] - res.x[n:]
    resid = np.abs(A @ x - b).max()
    if resid > 1e-7:
        raise AssertionError(f"reduced LP residual {resid:.2e} at theta={theta!r}, w={tuple(w)}")
    used = {tags[i]: x[i] for i in range(n) if abs(x[i]) > 1e-9}
    return float(c @ np.abs(x)), used


def werner_w(F):
    r = (1 - F) / 3
    return (F, r, r, r)



# ---------------------------------------------------------------------------------------------------------
# Noise-aware version (calibrated local noise folded into the algebra).
# Model, justified by the structure lemma:
#   * readout flip on m1 (prob qx)  == bit-flip (Psi+) error on the pair      -> composed into the weights
#   * readout flip on m2 + dephasing of a during feed-forward (prob qz) == Z_a error -> composed into the weights
#   * dephasing of b during the protocol (prob pb) == Z_b conjugation, applied after every telegate
#   * cut terms: the measured coherent term is shrunk by kappa (K -> kappa K, Za K -> kappa Za K)
# qz is fitted so that the phi=0 telegate reproduces the measured <X_a>; pb from the measured <X_b>.
def compose_weights(w, qz, qx):
    """Bell-diagonal weights (phi+, phi-, psi+, psi-) after independent extra Z (prob qz) and X (prob qx) errors."""
    wI, wZ, wX, wY = w
    # group Z2 x Z2 with Z=(1,0), X=(0,1), Y=(1,1); convolution with the independent product distribution
    e = {(0, 0): wI, (1, 0): wZ, (0, 1): wX, (1, 1): wY}
    d = {(0, 0): (1 - qz) * (1 - qx), (1, 0): qz * (1 - qx), (0, 1): (1 - qz) * qx, (1, 1): qz * qx}
    out = {k: 0.0 for k in e}
    for (a, b), p in e.items():
        for (c, f), q in d.items():
            out[((a + c) % 2, (b + f) % 2)] += p * q
    return (out[(0, 0)], out[(1, 0)], out[(0, 1)], out[(1, 1)])


def gamma_reduced_noisy(theta, w_pair, qz, qx, pb, kappa, phis, sep_local_noise=True):
    if not (0 <= qz < 0.5 and 0 <= qx < 0.5 and 0 <= pb < 0.5 and 0 < kappa <= 1.0 + 1e-9):
        raise ValueError(f"noise parameters out of range: qz={qz} qx={qx} pb={pb} kappa={kappa}")
    def Db(v):  # Z_b dephasing after the channel: (1-pb) v + pb ZaP∘v
        return (1 - pb) * v + pb * act_Z(act_P(v))
    cols, cost, tags = [], [], []
    for name, e in [("id", ID), ("P", P), ("Za", ZA), ("ZaP", ZAP)]:
        v = np.zeros(6); v[e] = 1; cols.append(v); cost.append(1.0); tags.append(name)
    for name, e in [("cutK", K), ("cutZK", ZK)]:
        v = np.zeros(6); v[e] = kappa; cols.append(v); cost.append(4.0); tags.append(name)
    w_eff = compose_weights(tuple(w_pair), qz, qx)
    for phi in phis:
        for sname, s in [("rho", w_eff)] + [(f"sep{i}", compose_weights(tuple(sv), qz, qx) if sep_local_noise else tuple(sv))
                                             for i, sv in enumerate(SEP_VERTICES)]:
            t = Db(T_vec(phi, s))
            for gname, g in [("", t), ("Za", act_Z(t)), ("P", act_P(t)), ("ZaP", act_Z(act_P(t)))]:
                cols.append(g); cost.append(1.0); tags.append(f"{gname}T[{sname},{float(phi)!r}]")
    A = np.array(cols).T; c = np.array(cost); b = U_vec(theta); n = A.shape[1]
    res = linprog(np.concatenate([c, c]), A_eq=np.hstack([A, -A]), b_eq=b, bounds=[(0, None)] * (2 * n), method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        raise RuntimeError(res.message)
    x = res.x[:n] - res.x[n:]
    resid = np.abs(A @ x - b).max()
    if resid > 1e-7:
        raise AssertionError(f"noisy reduced LP residual {resid:.2e}")
    return float(c @ np.abs(x)), {tags[i]: x[i] for i in range(n) if abs(x[i]) > 1e-9}


def column_noisy(tag, w_pair, qz, qx, pb, kappa, sep_local_noise=True):
    """The LP column of one tag, with exactly the formulas used in gamma_reduced_noisy (checked in tests)."""
    def Db(v):
        return (1 - pb) * v + pb * act_Z(act_P(v))
    base = {"id": ID, "P": P, "Za": ZA, "ZaP": ZAP}
    if tag in base:
        v = np.zeros(6); v[base[tag]] = 1; return v
    if tag in ("cutK", "cutZK"):
        v = np.zeros(6); v[K if tag == "cutK" else ZK] = kappa; return v
    import re
    m = re.match(r"(\w*)T\[(\w+),(.+)\]$", tag)
    if not m:
        raise ValueError(tag)
    G, sname, phi = m.group(1), m.group(2), float(m.group(3))
    if sname == "rho":
        s = compose_weights(tuple(w_pair), qz, qx)
    else:
        sv = tuple(SEP_VERTICES[int(sname[3:])])
        s = compose_weights(sv, qz, qx) if sep_local_noise else sv
    t = Db(T_vec(phi, s))
    return {"": t, "Za": act_Z(t), "P": act_P(t), "ZaP": act_Z(act_P(t))}[G]


def near_duplicate_groups(coefs, dphi):
    """Group telegate tags of the same kind (dressing + state) whose angles lie within dphi of a neighbour.
    Returns a list of groups [(tag, weight)], weight = the tag's own coefficient, so that a group refit with
    one scale factor x reproduces the original coefficients at x = 1. Other tags are singletons (weight 1)."""
    import re
    groups, by_kind = [], {}
    for t, c in coefs.items():
        m = re.match(r"(\w*)T\[(\w+),(.+)\]$", t)
        if m and dphi > 0:
            by_kind.setdefault((m.group(1), m.group(2)), []).append((float(m.group(3)), t, c))
        else:
            groups.append([(t, 1.0)])
    for kind, lst in by_kind.items():
        lst.sort()
        cur = [lst[0]]
        for item in lst[1:]:
            if item[0] - cur[-1][0] < dphi:
                cur.append(item)
            else:
                groups.append([(t, c) for _, t, c in cur] if len(cur) > 1 else [(cur[0][1], 1.0)])
                cur = [item]
        groups.append([(t, c) for _, t, c in cur] if len(cur) > 1 else [(cur[0][1], 1.0)])
    return groups


def coefficients_fixed_tags(theta, tags, w_pair, qz, qx, pb, kappa, tol=1e-8, return_resid=False, groups=None):
    """Coefficients on a FIXED set of tags (the circuits that were actually run) for new noise parameters.
    Least squares on the 6-dim algebra. At the calibration the tags come from the LP and represent U_theta
    exactly (tol 1e-8). Under a bootstrap perturbation a plan with < 6 tags may only represent it
    approximately; the caller then passes a looser tol and reports the residual (its effect on an
    observable is bounded by the residual times the largest |column entry|, i.e. <= resid)."""
    if groups is None:
        groups = [[(t, 1.0)] for t in tags]
    if sorted(t for g in groups for t, _ in g) != sorted(tags):
        raise AssertionError("groups must partition the tags exactly")
    A = np.array([sum(wt * column_noisy(t, w_pair, qz, qx, pb, kappa) for t, wt in g) for g in groups]).T
    b = U_vec(theta)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    resid = float(np.abs(A @ x - b).max())
    if resid > tol:
        raise AssertionError(f"fixed-tag solve residual {resid:.2e} > {tol:.0e}: tags {tags} cannot represent U_theta")
    out = {t: float(xg * wt) for xg, g in zip(x, groups) for t, wt in g}
    return (out, resid) if return_resid else out

"""
Certificates (primal and dual objective, residuals) for the symmetry-reduced PPT bound for U(theta)=exp(-i theta ZZ) assisted by one two-qubit state rho.

min t  s.t.  J+,J- >= 0,  J+^{T_B},J-^{T_B} >= 0,  Tr_out(J+ + J-) = t*1,  link(J+,rho)-link(J-,rho)=Choi(U).

Only the SUM of the two maps is trace preserving (up to t), so the bound covers signed instruments, i.e. protocols that
attach a sign to a measurement outcome. mode="separate" imposes Tr_out J+ = t+ 1 and Tr_out J- = t- 1 instead (v1).

Reduction: U commutes with exp(i alpha Z_a) and exp(i beta Z_b). Twirling each map over these phases (applied before
and undone after) is local, keeps every constraint and the objective, and makes J block diagonal in the charges
a-a' and b-b'. Largest block: 16x16 instead of 64x64.
"""
import itertools
import numpy as np, cvxpy as cp

SECT = {"D": [(0, 0), (1, 1)], "F0": [(0, 1)], "F1": [(1, 0)]}   # (input bit, output bit)
BELL = {"phi+": [1, 0, 0, 1], "phi-": [1, 0, 0, -1], "psi+": [0, 1, 1, 0], "psi-": [0, 1, -1, 0]}

def bell_diag(w):
    return sum(w[k] * np.outer(v, v) / 2 for k, v in ((k, np.array(v, float)) for k, v in BELL.items()))

def pair(model, F):
    r = {"phi+": F, "phi-": 0., "psi+": 0., "psi-": 0.}
    if model == "werner":
        for k in ("phi-", "psi+", "psi-"): r[k] = (1 - F) / 3
    else:
        r[{"dephased_phi-": "phi-", "bitflip_psi+": "psi+", "psi-_only": "psi-"}[model]] = 1 - F
    return bell_diag(r)

def gamma_ppt(theta, rho, mode="signed"):
    th = lambda a, b: np.exp(-1j * theta * (1 - 2 * a) * (1 - 2 * b))
    cons, tr, links = [], [{}, {}], [{}, {}]
    for s in (0, 1):
        T = {(a, b): 0 for a in (0, 1) for b in (0, 1)}
        for sa, sb in itertools.product(SECT, SECT):
            A, B = SECT[sa], SECT[sb]; nA, nB = len(A), len(B); d = nA * nB * 4
            J = cp.Variable((d, d), hermitian=True)
            ix = lambda i, j, e1, e2: ((i * nB + j) * 2 + e1) * 2 + e2
            Pm = np.zeros((d * d, d * d))               # partial transpose on (b, b', e2), column-major vec
            for i, j, e, f, k, l, g, h in itertools.product(range(nA), range(nB), (0, 1), (0, 1), range(nA), range(nB), (0, 1), (0, 1)):
                r, c = ix(i, j, e, f), ix(k, l, g, h); r2, c2 = ix(i, l, e, h), ix(k, j, g, f)
                Pm[r2 + d * c2, r + d * c] = 1
            import scipy.sparse as sp
            cons += [J >> 0, cp.reshape(sp.csr_matrix(Pm) @ cp.vec(J, order="F"), (d, d), order="F") >> 0]
            for i, j in itertools.product(range(nA), range(nB)):
                sl = slice(ix(i, j, 0, 0), ix(i, j, 0, 0) + 4)
                T[(A[i][0], B[j][0])] = T[(A[i][0], B[j][0])] + J[sl, sl]
            L = {}
            for i, j, k, l in itertools.product(range(nA), range(nB), range(nA), range(nB)):
                r, c = ix(i, j, 0, 0), ix(k, l, 0, 0)
                L[(i, j, k, l)] = cp.sum(cp.multiply(rho, J[r:r + 4, c:c + 4]))
            links[s][(sa, sb)] = L
        tr[s] = T
    if mode == "signed":
        t = cp.Variable(); obj = t
        cons += [tr[0][k] + tr[1][k] == t * np.eye(4) for k in tr[0]]
    else:
        p = cp.Variable(2); obj = cp.sum(p)
        cons += [tr[s][k] == p[s] * np.eye(4) for s in (0, 1) for k in tr[s]]
    for key, L in links[0].items():
        for (i, j, k, l), v in L.items():
            target = 0
            if key == ("D", "D"): target = th(i, j) * np.conj(th(k, l))
            if (i, j) <= (k, l): cons.append(v - links[1][key][(i, j, k, l)] == target)
    pr = cp.Problem(cp.Minimize(obj), cons)
    import clarabel, scipy.sparse as sp
    from cvxpy.reductions.solvers.conic_solvers.clarabel_conif import dims_to_solver_cones
    data = pr.get_problem_data("CLARABEL")[0]
    A, b, c = sp.csc_matrix(data["A"]), data["b"], data["c"]
    st = clarabel.DefaultSettings(); st.verbose = False
    sol = clarabel.DefaultSolver(sp.csc_matrix((len(c), len(c))), c, A, b, dims_to_solver_cones(data["dims"]), st).solve()
    return dict(status=str(sol.status), primal=float(sol.obj_val), dual=float(sol.obj_val_dual), r_primal=float(sol.r_prim), r_dual=float(sol.r_dual), iterations=int(sol.iterations))

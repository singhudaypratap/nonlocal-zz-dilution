"""Joint cut of n rotations separated by random unitaries, with ONE ancilla per processor (double Hadamard test).
Checks that the signed sum reproduces the circuit and that its cost is 1 + 2[(1+sin 2 theta)^n - 1]/(1-2pm)^2.
Usage: python joint_cut_check.py"""
import itertools
from functools import reduce
import numpy as np

rng = np.random.default_rng(5)
Z, I, H, Sd = np.diag([1., -1]), np.eye(2), np.array([[1, 1], [1, -1]]) / 2 ** .5, np.diag([1, -1j])
kr = lambda *a: reduce(np.kron, a)

def haar(d):
    q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return q * (np.diag(r) / abs(np.diag(r)))

def check(n, theta, pm):
    """Registers: ancilla A, a, b, ancilla B. Returns (largest error, cost, formula)."""
    V = [haar(4) for _ in range(n - 1)]; g = haar(4)[:, 0]; rho = np.outer(g, g.conj())
    U = np.diag(np.exp(-1j * theta * np.diag(kr(Z, Z)))); exact = rho
    for t in range(n):
        exact = U @ exact @ U.conj().T
        if t < n - 1: exact = V[t] @ exact @ V[t].conj().T
    c, s, eta = np.cos(theta), np.sin(theta), 1 - 2 * pm
    strings = list(itertools.product((0, 1), repeat=n)); w = lambda k: np.prod([(-1j * s) if x else c for x in k])
    pick = lambda x: Z if x else I
    P0, P1 = np.diag([1., 0]), np.diag([0, 1.])
    out, cost = np.zeros((4, 4), complex), 0.0
    for k in strings:                                              # k = k': local Pauli operations, no ancilla
        r = rho
        for t in range(n):
            G = kr(Z, Z) if k[t] else np.eye(4); r = G @ r @ G
            if t < n - 1: r = V[t] @ r @ V[t].conj().T
        out += abs(w(k)) ** 2 * r; cost += abs(w(k)) ** 2
    plus = np.ones((2, 1)) / 2 ** .5
    for k, k2 in itertools.combinations(strings, 2):
        z = w(k) * np.conj(w(k2)); m = abs(z)
        W = kr(np.diag([z / m, 1]), np.eye(4), I) @ kr(plus, np.eye(4), plus); r = W @ rho @ W.conj().T
        for t in range(n):
            C = (kr(P0, pick(k[t]), I, I) + kr(P1, pick(k2[t]), I, I)) @ (kr(I, I, pick(k[t]), P0) + kr(I, I, pick(k2[t]), P1))
            r = C @ r @ C.conj().T
            if t < n - 1: r = kr(I, V[t], I) @ r @ kr(I, V[t], I).conj().T
        for basis, sign in ((H, 1), (H @ Sd, -1)):                  # both ancillas in X, then both in Y
            for ma, mb in itertools.product((0, 1), repeat=2):
                M = kr(basis[ma:ma + 1], np.eye(4), basis[mb:mb + 1])
                noisy = eta ** 2 * (-1) ** (ma + mb)                # independent symmetric readout flips, averaged
                out += 2 * m / eta ** 2 * sign * noisy * (M @ r @ M.conj().T)
            cost += 2 * m / eta ** 2
    return abs(out - exact).max(), cost, 1 + 2 * ((1 + np.sin(2 * theta)) ** n - 1) / eta ** 2

if __name__ == "__main__":
    for n, pm in itertools.product((1, 2, 3), (0, .015, .03)):
        e, cost, f = check(n, .23, pm); assert e < 1e-12 and abs(cost - f) < 1e-12
        print(f"n={n} pm={pm}: error {e:.1e}, cost {cost:.6f}, formula {f:.6f}")

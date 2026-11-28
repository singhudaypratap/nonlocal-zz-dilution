"""Exp 4: full-family achievable optimum (reduced LP, continuous phi) on the exp2 grid, all four noise models.
Includes local-Clifford relabelling of the pair's error components (permutations of (w_Z, w_X, w_Y))."""
import json, sys, itertools, time, argparse, numpy as np
from reduced_lp import gamma_reduced
from core import cut_gamma_rzz
ap = argparse.ArgumentParser(); ap.add_argument("ppt_jsonl"); ap.add_argument("--models", required=True)
ap.add_argument("--phi_points", type=int, required=True); ap.add_argument("--out", required=True)
A = ap.parse_args()
ppt = {}
for l in open(A.ppt_jsonl):
    r = json.loads(l); ppt[(round(r['theta_over_pi'], 6), round(r['F'], 2), r['model'])] = r['gamma_ppt']
thetas = [1/64, 1/32, 3/64, 1/16, 3/32, 1/8, 5/32, 3/16, 7/32, 1/4]
Fs = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
def w_of(m, F):
    r = 1 - F
    return {"werner": (F, r/3, r/3, r/3), "dephased_phi-": (F, r, 0, 0), "bitflip_psi+": (F, 0, r, 0), "psi-_only": (F, 0, 0, r)}[m]
phis = list(np.linspace(-np.pi/2, np.pi/2, A.phi_points))
rows = []; t0 = time.time()
for m in A.models.split(","):
    print("model", m, flush=True)
    for th_pi in thetas:
        for F in Fs:
            th = th_pi*np.pi; w = w_of(m, F)
            best = None
            perms = [w[1:]] if m == "werner" else set(itertools.permutations(w[1:]))
            for perm in perms:     # local Clifford relabelling of the error axes
                g, _ = gamma_reduced(th, (w[0],) + perm, phis)
                best = g if best is None else min(best, g)
            rows.append(dict(model=m, theta_over_pi=th_pi, F=F, gamma_achievable=best,
                             gamma_ppt=ppt[(round(th_pi, 6), round(F, 2), m)], gamma_cut=cut_gamma_rzz(th)))
assert all(r["gamma_achievable"] >= r["gamma_ppt"] - 2e-5 for r in rows), "achievable below PPT lower bound"
assert all(r["gamma_achievable"] <= r["gamma_cut"] + 1e-9 for r in rows)
json.dump({"rows": rows, "phi_grid": f"{A.phi_points} points in [-pi/2, pi/2]"}, open(A.out, "w"), indent=1)
print(f"{len(rows)} points, {time.time()-t0:.0f}s, gates PASS")
for m in A.models.split(","):
    g = [r["gamma_achievable"]/r["gamma_ppt"]-1 for r in rows if r["model"] == m and 0.5 < r["F"] < 1]
    print(f"{m:14s}: gap to PPT  median {100*np.median(g):.1f}%  max {100*max(g):.1f}%")

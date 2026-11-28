"""
Exp 2 (server): PPT lower bound γ_PPT(θ, ρ) for one-noisy-Bell-pair-assisted RZZ(θ),
compared with (i) telegate + optimal mitigation, (ii) resource-free optimal cut.
Usage: python run_exp2_server.py --solver CLARABEL --workers 10 --out results/exp2_server.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse, json, time, platform, itertools
import numpy as np
from multiprocessing import Pool

CFG = {
    "thetas_over_pi": [1/64, 1/32, 3/64, 1/16, 3/32, 1/8, 5/32, 3/16, 7/32, 1/4],
    "F_values": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
    # Bell-diagonal noise orientations (Hart thesis Ch.4: cost depends on orientation)
    "noise_models": ["werner", "dephased_phi-", "bitflip_psi+", "psi-_only"],
    "telegate_local_noise": {"p2_local": 0.0, "p_meas": 0.0},  # ideal local ops for this comparison
}

def rho_of(model, F):
    from noisy_cut import bell_diagonal, werner
    if model == "werner": return werner(F)
    rest = 1.0 - F
    w = {"phi+": F, "phi-": 0.0, "psi+": 0.0, "psi-": 0.0}
    key = {"dephased_phi-": "phi-", "bitflip_psi+": "psi+", "psi-_only": "psi-"}[model]
    w[key] = rest
    return bell_diagonal(w)

def job(args):
    th_pi, F, model, solver = args
    from noisy_cut import gamma_ppt
    th = th_pi * np.pi
    t = time.time()
    g, st = gamma_ppt(th, rho_of(model, F), solver)
    return {"theta_over_pi": th_pi, "F": F, "model": model, "gamma_ppt": g,
            "status": st, "seconds": time.time() - t}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", required=True, choices=["CLARABEL", "SCS"])
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cvxpy, scipy, clarabel
    from core import telegate_gamma_optimal, cut_gamma_rzz
    tasks = list(itertools.product(CFG["thetas_over_pi"], CFG["F_values"], CFG["noise_models"], [a.solver]))
    print(f"{len(tasks)} SDPs, {a.workers} workers, solver {a.solver}", flush=True)
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, tasks), 1):
            rows.append(r)
            print(f"[{i}/{len(tasks)}] θ={r['theta_over_pi']:.4f}π F={r['F']:.2f} {r['model']:14s} "
                  f"γ_PPT={r['gamma_ppt']:.5f} {r['status']} {r['seconds']:.0f}s", flush=True)
    bad = [r for r in rows if r["status"] != "optimal"]
    # reference curves (cheap, single process)
    ref = []
    for th_pi in CFG["thetas_over_pi"]:
        for F in CFG["F_values"]:
            ref.append({"theta_over_pi": th_pi, "F": F,
                        "gamma_cut": cut_gamma_rzz(th_pi * np.pi),
                        "gamma_tele_werner": telegate_gamma_optimal(th_pi * np.pi, max(F, 0.2500001), **CFG["telegate_local_noise"])})
    json.dump({"config": CFG, "solver": a.solver, "rows": rows, "reference": ref,
               "non_optimal": bad, "wall_seconds": time.time() - t0,
               "env": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                       "cvxpy": cvxpy.__version__, "clarabel": clarabel.__version__}},
              open(a.out, "w"), indent=1)
    print(f"DONE in {time.time()-t0:.0f}s; non-optimal statuses: {len(bad)}", flush=True)

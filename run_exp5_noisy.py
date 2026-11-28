"""
Exp 5 (server): achievable overheads with noisy local hardware.
For every (noise level, pair model, theta, F): gamma for 'cut', 'purify' (telegate at theta, best LP mix) and
'proposed' (angle-dilution family, phi grid). Incremental JSONL + resume, like run_exp2_server.py.

Usage:
  python run_exp5_noisy.py --workers 12 --out results/exp5_noisy.jsonl
  python run_exp5_noisy.py --workers 1 --out results/exp5_smoke.jsonl --smoke
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, json, time, itertools
import numpy as np
from multiprocessing import Pool

CFG = {
    "thetas_over_pi": [1/64, 1/32, 3/64, 1/16, 3/32, 1/8, 5/32, 3/16, 7/32, 1/4],
    "F_values": [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99],
    # (p2, pm): ideal; Heron-class (assumed, to be replaced by device calibration); 2x worse
    "noise_levels": {"ideal": (0.0, 0.0), "ibm_like": (0.003, 0.015), "noisy_x2": (0.006, 0.03)},
    "pair_models": ["werner", "bitflip_psi+"],
    "phi_grid_points": 49,
}


def w_of(model, F):
    r = 1 - F
    return {"werner": (F, r/3, r/3, r/3), "bitflip_psi+": (F, 0.0, r, 0.0)}[model]


def job(task):
    level, model, th_pi, F = task
    from protocol_noisy import solve
    p2, pm = CFG["noise_levels"][level]
    th = th_pi * np.pi
    phis = np.linspace(-np.pi/2, np.pi/2, CFG["phi_grid_points"])
    t = time.time()
    w = w_of(model, F)
    out = {"level": level, "p2": p2, "pm": pm, "model": model, "theta_over_pi": th_pi, "F": F,
           "gamma_cut": solve(th, w, p2, pm, "cut"),
           "gamma_purify": solve(th, w, p2, pm, "purify"),
           "gamma_proposed": solve(th, w, p2, pm, "proposed", phis)}
    out["seconds"] = time.time() - t
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    tasks = list(itertools.product(CFG["noise_levels"], CFG["pair_models"], CFG["thetas_over_pi"], CFG["F_values"]))
    # order so that one F per worker reuses its telegate-PTM cache across thetas
    tasks.sort(key=lambda t: (t[0], t[1], t[3], t[2]))
    if a.smoke:
        tasks = [("ibm_like", "werner", 1/16, 0.70)]
    done = set()
    if os.path.exists(a.out) and not a.smoke:
        for ln in open(a.out):
            r = json.loads(ln); done.add((r["level"], r["model"], r["theta_over_pi"], r["F"]))
    tasks = [t for t in tasks if t not in done]
    print(f"{len(done)} done, {len(tasks)} to run, {a.workers} workers", flush=True)
    t0 = time.time()
    with open(a.out, "a") as fh, Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, tasks, chunksize=10), 1):
            # physics gates: the proposed family contains both baselines, so it can never be worse
            assert r["gamma_proposed"] <= min(r["gamma_cut"], r["gamma_purify"]) + 1e-7, r
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"[{i}/{len(tasks)}] {r['level']:9s} {r['model']:12s} θ={r['theta_over_pi']:.4f}π F={r['F']:.2f} "
                  f"cut {r['gamma_cut']:.4f} purify {r['gamma_purify']:.4f} proposed {r['gamma_proposed']:.4f} "
                  f"({r['seconds']:.0f}s)", flush=True)
    print(f"DONE in {time.time()-t0:.0f}s", flush=True)

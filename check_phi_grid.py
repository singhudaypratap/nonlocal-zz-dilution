"""
Grid check for Sec. VIII / Fig. 3: recompute gamma_proposed on the whole 600-point noisy grid with a dense
teleport-angle grid (1441 points, spacing pi/1440) and compare with the published 49-point grid (spacing pi/48).

The 49-point grid is a subset of the 1441-point grid (1440 / 48 = 30), so the dense optimum can only be lower
or equal; the script asserts this. Everything else (noise levels, pair models, theta, F, LP) is imported from
run_exp5_noisy.py, so the two runs differ only in the angle grid.

The work is CPU-bound (dense-matrix channel simulation + HiGHS LP); a GPU does not speed it up.
Memory: about 1.5-2.5 GB per worker for the 1441-point LP (256 x ~323k constraint matrix).

Usage:
  python check_phi_grid.py run     --points 1441 --workers 6 --out results/exp5_grid1441.jsonl
  python check_phi_grid.py run     --points 1441 --workers 1 --out results/grid_smoke.jsonl --smoke
  python check_phi_grid.py compare --dense results/exp5_grid1441.jsonl --coarse results/final_table_noisy.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, csv, itertools, json, time
import numpy as np
from multiprocessing import Pool

from run_exp5_noisy import CFG, w_of

def key(level, model, th_pi, F):
    return (level, model, round(float(th_pi), 8), round(float(F), 4))


def job(task):
    level, model, th_pi, F, n_pts = task
    from protocol_noisy import solve
    p2, pm = CFG["noise_levels"][level]
    phis = np.linspace(-np.pi / 2, np.pi / 2, n_pts)
    t = time.time()
    g = solve(th_pi * np.pi, w_of(model, F), p2, pm, "proposed", phis)
    return {"level": level, "model": model, "theta_over_pi": th_pi, "F": F, "phi_points": n_pts,
            "gamma_proposed": g, "seconds": time.time() - t}


def run(a):
    tasks = list(itertools.product(CFG["noise_levels"], CFG["pair_models"], CFG["thetas_over_pi"], CFG["F_values"]))
    tasks.sort(key=lambda t: (t[0], t[1], t[3], t[2]))  # same (level, model, F) together -> PTM cache reuse
    if a.smoke:
        tasks = [("ibm_like", "werner", 1 / 16, 0.70)]
    done = set()
    if os.path.exists(a.out) and not a.smoke:
        for ln in open(a.out):
            r = json.loads(ln)
            if r["phi_points"] != a.points:
                raise SystemExit(f"{a.out} holds a {r['phi_points']}-point run; use a new --out")
            done.add(key(r["level"], r["model"], r["theta_over_pi"], r["F"]))
    todo = [t + (a.points,) for t in tasks if key(*t) not in done]
    print(f"{len(done)} done, {len(todo)} to run, {a.points} angles, {a.workers} workers", flush=True)
    t0 = time.time()
    with open(a.out, "a") as fh, Pool(a.workers, maxtasksperchild=20) as pool:
        for i, r in enumerate(pool.imap_unordered(job, todo, chunksize=10), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"[{i}/{len(todo)}] {r['level']:9s} {r['model']:12s} th={r['theta_over_pi']:.4f}pi F={r['F']:.2f} "
                  f"proposed {r['gamma_proposed']:.6f} ({r['seconds']:.0f}s)", flush=True)
    print(f"DONE in {time.time() - t0:.0f}s", flush=True)


def compare(a):
    dense = {}
    for ln in open(a.dense):
        r = json.loads(ln)
        dense[key(r["level"], r["model"], r["theta_over_pi"], r["F"])] = r
    coarse = {}
    with open(a.coarse) as fh:
        for r in csv.DictReader(fh):
            coarse[key(r["level"], r["model"], r["theta_over_pi"], r["F"])] = {k: float(r[k]) for k in
                                                                            ("gamma_cut", "gamma_purify", "gamma_proposed")}
    missing = set(coarse) - set(dense)
    if missing:
        raise SystemExit(f"dense run incomplete: {len(missing)} of {len(coarse)} points missing")
    rel, rows = [], []
    for k, c in coarse.items():
        gd, gc = dense[k]["gamma_proposed"], c["gamma_proposed"]
        # dense grid contains the coarse grid, so the LP optimum cannot rise (LP tolerance 1e-7)
        assert gd <= gc + 1e-7, (k, gd, gc)
        base = min(c["gamma_cut"], c["gamma_purify"])
        rows.append((k, 100 * (1 - gc / base), 100 * (1 - gd / base)))
        rel.append(gc / gd - 1)
    rel = np.array(rel)
    i = int(rel.argmax()); kmax = list(coarse)[i]
    print(f"points compared: {len(rel)}")
    print(f"gamma_proposed(49) / gamma_proposed({next(iter(dense.values()))['phi_points']}) - 1: "
          f"median {np.median(rel):.2e}  max {rel.max():.2e} at {kmax}")
    for lev in CFG["noise_levels"]:
        sel = [(g49, gd) for k, g49, gd in rows if k[0] == lev and k[1] == "werner"]
        g49, gd = np.array(sel).T
        print(f"{lev:9s} werner reduction [%]: 49-grid median {np.median(g49):.2f} max {g49.max():.2f} | "
              f"dense median {np.median(gd):.2f} max {gd.max():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--points", type=int, required=True)
    r.add_argument("--workers", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--smoke", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--dense", required=True)
    c.add_argument("--coarse", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else compare(a)

"""Primal and dual objectives and residuals of the PPT program, Werner and single-error grids. Usage: python run_ppt_certificates.py OUT WORKERS"""
import json, os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ppt_certified import gamma_ppt, pair
TH = [1/64, 1/32, 3/64, 1/16, 3/32, 1/8, 5/32, 3/16, 7/32, 1/4]
def job(a):
    warnings.filterwarnings("ignore")
    m, t, F = a
    return dict(model=m, theta_over_pi=t, F=F, **gamma_ppt(t * np.pi, pair(m, F), "signed"))
if __name__ == "__main__":
    p, w = sys.argv[1], int(sys.argv[2])
    tasks = [(m, t, round(.5 + .05 * i, 2)) for m in ("bitflip_psi+", "werner") for i in range(1, 10) for t in TH]
    done = {(r["model"], r["theta_over_pi"], r["F"]) for r in map(json.loads, open(p))} if os.path.exists(p) else set()
    with ProcessPoolExecutor(w) as ex, open(p, "a") as f:
        for r in ex.map(job, [t for t in tasks if t not in done]): f.write(json.dumps(r) + "\n"); f.flush()
    print("DONE", flush=True)

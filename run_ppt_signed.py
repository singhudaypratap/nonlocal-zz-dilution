"""Recompute the PPT bound (signed instruments allowed) on the 440-point grid. Usage: python run_ppt_signed.py OUT WORKERS"""
import json, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ppt_reduced import gamma_ppt, pair
TH = [1/64, 1/32, 3/64, 1/16, 3/32, 1/8, 5/32, 3/16, 7/32, 1/4]
FS = [round(.5 + .05 * i, 2) for i in range(11)]
def job(a):
    warnings.filterwarnings("ignore")
    m, t, F = a; t0 = time.time(); g, s, sv = gamma_ppt(t * np.pi, pair(m, F), "signed")
    return dict(model=m, theta_over_pi=t, F=F, gamma_ppt=g, status=s, solver=sv, seconds=time.time() - t0)
if __name__ == "__main__":
    p, w = sys.argv[1], int(sys.argv[2])
    tasks = [(m, t, F) for m in ("werner", "bitflip_psi+", "dephased_phi-", "psi-_only") for F in FS for t in TH]
    done = {(r["model"], r["theta_over_pi"], r["F"]) for r in map(json.loads, open(p))} if os.path.exists(p) else set()
    with ProcessPoolExecutor(w) as ex, open(p, "a") as f:
        for r in ex.map(job, [t for t in tasks if t not in done]):
            f.write(json.dumps(r) + "\n"); f.flush()
    print("DONE", flush=True)

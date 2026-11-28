"""Exp 1: optimal mitigation overhead of telegated RZZ(θ) vs optimal gate-cut overhead."""
import json, time, numpy as np, platform
import cvxpy, scipy
from core import telegate_gamma_optimal, telegate_gamma, cut_gamma_rzz

CFG = {  # experimental parameters (explicit, recorded with results)
    "p2_local": 0.005,      # local 2q depolarizing per QPU (≈ current SC/ion 2q error)
    "p_meas": 0.01,         # mid-circuit readout flip probability
    "thetas": list(np.linspace(np.pi/64, np.pi/4, 16)),
    "F_eprs": [0.80, 0.83, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99],
}
t0 = time.time()
rows = []
for F in CFG["F_eprs"]:
    for th in CFG["thetas"]:
        g_opt = telegate_gamma_optimal(th, F, CFG["p2_local"], CFG["p_meas"])
        g_twirl, infid = telegate_gamma(th, F, CFG["p2_local"], CFG["p_meas"])  # Pauli-diag approx (exact only at Clifford θ)
        rows.append(dict(F=F, theta=th, g_tele_opt=g_opt, g_tele_pauli_approx=g_twirl,
                         infidelity=infid, g_cut=cut_gamma_rzz(th)))
json.dump({"config": CFG, "rows": rows,
           "env": {"python": platform.python_version(), "numpy": np.__version__,
                   "scipy": scipy.__version__, "cvxpy": cvxpy.__version__}},
          open("results/exp1_crossover.json", "w"), indent=1)
print(f"done {len(rows)} points in {time.time()-t0:.0f}s")
# crossover: smallest theta where telegate beats cut, per F
for F in CFG["F_eprs"]:
    rs = [r for r in rows if r["F"] == F]
    win = [r["theta"] for r in rs if r["g_tele_opt"] < r["g_cut"]]
    r4 = rs[-1]
    print(f"F={F:.2f}  γ_tele(π/4)={r4['g_tele_opt']:.3f}  γ_cut(π/4)=3  "
          f"telegate wins for θ ≥ {min(win)/np.pi:.3f}π" if win else f"F={F:.2f}  cut always wins")

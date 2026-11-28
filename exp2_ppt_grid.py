"""Exp 2: PPT lower bound γ_PPT(θ, ρ) vs telegate (ideal local ops) and resource-free cut."""
import json, time, numpy as np
from noisy_cut import gamma_ppt, werner, bell_diagonal
from core import telegate_gamma_optimal, cut_gamma_rzz

thetas = [np.pi/32, np.pi/16, np.pi/8, 3*np.pi/16, np.pi/4]
Fs = [0.55, 0.65, 0.75, 0.85, 0.95]
def dephased(F):   # noise only along phi- (Z-type) -- 'orientation' test (Hart, Ch. 4)
    return bell_diagonal({"phi+": F, "phi-": 1-F, "psi+": 0.0, "psi-": 0.0})
def bitflip(F):    # noise only along psi+ (X-type)
    return bell_diagonal({"phi+": F, "phi-": 0.0, "psi+": 1-F, "psi-": 0.0})
rows=[]
t0=time.time()
for th in thetas:
    print(f"θ={th/np.pi:.4f}π  γ_cut={cut_gamma_rzz(th):.3f}", flush=True)
    for F in Fs:
        r = {"theta": th, "F": F, "g_cut": cut_gamma_rzz(th)}
        for name, rho in [("werner", werner(F)), ("dephased", dephased(F)), ("bitflip", bitflip(F))]:
            r[f"ppt_{name}"], st = gamma_ppt(th, rho)
            assert st == "optimal", st
        r["tele_werner_ideal_local"] = telegate_gamma_optimal(th, F, 0.0, 0.0)
        rows.append(r)
        print(f"  F={F}: PPT W={r['ppt_werner']:.3f} Zdeph={r['ppt_dephased']:.3f} Xflip={r['ppt_bitflip']:.3f} | telegate(W)={r['tele_werner_ideal_local']:.3f}", flush=True)
json.dump(rows, open("results/exp2_ppt_grid.json","w"), indent=1)
print(f"{time.time()-t0:.0f}s")

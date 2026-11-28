"""Exp 3: achievable LOCC upper bound γ_LOCC(θ, ρ) on the exp2 grid (Werner + one non-Werner orientation)."""
import json, time, numpy as np, scipy, platform, sys
from protocol_lp import gamma_locc, telegate_channel
from noisy_cut import werner, bell_diagonal, BELL
from core import rzz, cut_gamma_rzz

# validation: telegate with a perfect Bell pair reproduces RZZ exactly
rng = np.random.default_rng(7)
for th in [0.1, np.pi/4, 1.2]:
    A = rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)); r = A@A.conj().T; r/=np.trace(r)
    U = rzz(th); assert np.allclose(telegate_channel(th, np.outer(BELL['phi+'],BELL['phi+']))(r), U@r@U.conj().T, atol=1e-12)
print("telegate(perfect pair) == RZZ: OK", flush=True)

ppt = {}
for l in open(sys.argv[1]):
    r = json.loads(l); ppt[(round(r['theta_over_pi'],6), round(r['F'],2), r['model'])] = r['gamma_ppt']
thetas = [1/64, 1/32, 3/64, 1/16, 3/32, 1/8, 5/32, 3/16, 7/32, 1/4]
Fs = [0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,1.00]
models = {"werner": werner, "bitflip_psi+": lambda F: bell_diagonal({"phi+":F,"phi-":0,"psi+":1-F,"psi-":0})}
rows=[]; t0=time.time()
for m, f in models.items():
    for th_pi in thetas:
        th = th_pi*np.pi
        phis = sorted(set([th, np.pi/4, 2*th, th/2, -th, 0.0]))
        for F in Fs:
            g, used = gamma_locc(th, f(F), phis)
            p = ppt[(round(th_pi,6), round(F,2), m)]
            rows.append(dict(model=m, theta_over_pi=th_pi, F=F, gamma_locc=g, gamma_ppt=p, gamma_cut=cut_gamma_rzz(th),
                             gamma_purify_teleport=(2/F-1) if m=="werner" else None, n_terms=len(used)))
# physics gates
assert all(r["gamma_locc"] >= r["gamma_ppt"] - 2e-5 for r in rows), "LOCC below PPT lower bound!"
assert all(r["gamma_locc"] <= r["gamma_cut"] + 1e-9 for r in rows)
json.dump({"rows": rows, "env": {"numpy": np.__version__, "scipy": scipy.__version__, "python": platform.python_version()},
           "dictionary_phis": "theta, pi/4, 2theta, theta/2, -theta, 0"}, open("results/exp3_locc.json","w"), indent=1)
w = [r for r in rows if r["model"]=="werner" and 0.5 < r["F"] < 1]
gap_new = [r["gamma_locc"]/r["gamma_ppt"]-1 for r in w]
gain_cut = [1 - r["gamma_locc"]/min(r["gamma_cut"], r["gamma_purify_teleport"]) for r in w]
print(f"{len(rows)} LPs in {time.time()-t0:.0f}s; gates PASS")
print(f"Werner: gap achievable-vs-PPT median {100*np.median(gap_new):.1f}% max {100*max(gap_new):.1f}%")
print(f"Werner: reduction vs best achievable baseline (cut, purify+teleport): median {100*np.median(gain_cut):.1f}% max {100*max(gain_cut):.1f}%")
